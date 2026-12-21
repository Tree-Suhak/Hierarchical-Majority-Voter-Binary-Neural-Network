import csv
import os
import random
from collections import OrderedDict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms


CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2471, 0.2435, 0.2616)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cifar10_loaders(root, batch_size, workers, download=False):
    train_transform = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )
    test_transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD)]
    )
    train_set = datasets.CIFAR10(root=root, train=True, download=download, transform=train_transform)
    test_set = datasets.CIFAR10(root=root, train=False, download=download, transform=test_transform)
    common = dict(num_workers=workers, pin_memory=True)
    train_loader = torch.utils.data.DataLoader(
        train_set, batch_size=batch_size, shuffle=True, **common
    )
    test_loader = torch.utils.data.DataLoader(
        test_set, batch_size=batch_size, shuffle=False, **common
    )
    return train_loader, test_loader


def checkpoint_state_dict(checkpoint):
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        return checkpoint["state_dict"]
    return checkpoint


def strip_module_prefix(state_dict):
    return OrderedDict(
        (key[7:] if key.startswith("module.") else key, value)
        for key, value in state_dict.items()
    )


def load_weights(model, path, strict=True, allowed_missing_suffixes=()):
    checkpoint = torch.load(path, map_location="cpu")
    state = strip_module_prefix(checkpoint_state_dict(checkpoint))
    incompatible = model.load_state_dict(state, strict=False)
    missing = [
        key
        for key in incompatible.missing_keys
        if not any(key.endswith(suffix) for suffix in allowed_missing_suffixes)
    ]
    unexpected = list(incompatible.unexpected_keys)
    if strict and (missing or unexpected):
        raise RuntimeError(
            "checkpoint mismatch: missing={} unexpected={}".format(missing, unexpected)
        )
    if incompatible.missing_keys or incompatible.unexpected_keys:
        print(
            "checkpoint compatibility: allowed_missing={} unexpected={}".format(
                list(incompatible.missing_keys), list(incompatible.unexpected_keys)
            ),
            flush=True,
        )
    return checkpoint


def replace_classifier(model, num_classes=10):
    for name in ("linear", "fc", "classifier"):
        layer = getattr(model, name, None)
        if isinstance(layer, nn.Linear):
            if layer.out_features != num_classes:
                setattr(model, name, nn.Linear(layer.in_features, num_classes))
            return model
    raise RuntimeError("could not find teacher classifier named linear/fc/classifier")


def build_teacher(num_classes=10, backend="pytorch_cifar100"):
    if backend == "pytorch_cifar100":
        from pytorch_cifar100.models import resnet

        return replace_classifier(resnet.resnet18(), num_classes)
    if backend == "huyvnphan":
        # Add the cloned PyTorch_CIFAR10 repository to PYTHONPATH before use.
        from cifar10_models.resnet import resnet18

        return resnet18(pretrained=False, num_classes=num_classes)
    raise ValueError("unsupported teacher backend: {}".format(backend))


def label_smoothing_ce(logits, target, smoothing=0.1):
    classes = logits.size(1)
    log_prob = F.log_softmax(logits, dim=1)
    with torch.no_grad():
        true_dist = torch.full_like(log_prob, smoothing / (classes - 1))
        true_dist.scatter_(1, target.unsqueeze(1), 1.0 - smoothing)
    return torch.mean(torch.sum(-true_dist * log_prob, dim=1))


def kd_loss(student_logits, teacher_logits, temperature=1.0):
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    teacher_prob = F.softmax(teacher_logits.detach() / temperature, dim=1)
    student_log_prob = F.log_softmax(student_logits / temperature, dim=1)
    return torch.mean(torch.sum(-teacher_prob * student_log_prob, dim=1)) * temperature**2


def hybrid_loss(student_logits, teacher_logits, target, alpha=0.5, temperature=4.0, smoothing=0.1):
    hard = label_smoothing_ce(student_logits, target, smoothing)
    soft = kd_loss(student_logits, teacher_logits, temperature)
    return (1.0 - alpha) * hard + alpha * soft, hard, soft


def objective_loss(
    objective,
    student_logits,
    target,
    teacher_logits=None,
    alpha=0.5,
    temperature=1.0,
    smoothing=0.1,
):
    """Return total, hard-label CE, and teacher-distribution KD losses.

    `kd` with temperature 1 exactly reproduces the legacy PopBin/ReActNet
    DistributionLoss. `hybrid` is an explicit ablation, not the default.
    """
    hard = label_smoothing_ce(student_logits, target, smoothing)
    soft = None
    if objective in ("kd", "hybrid"):
        if teacher_logits is None:
            raise ValueError("teacher logits are required for kd/hybrid")
        soft = kd_loss(student_logits, teacher_logits, temperature)
    if objective == "kd":
        total = soft
    elif objective == "hybrid":
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")
        total = (1.0 - alpha) * hard + alpha * soft
    elif objective == "ce":
        total = hard
    else:
        raise ValueError("unsupported objective: {}".format(objective))
    return total, hard, soft


def build_adam(model, learning_rate, weight_decay):
    """Apply decay only to convolution kernels, never thresholds/bias/alpha."""
    trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    decay = [p for _, p in trainable if p.ndim == 4]
    decay_ids = {id(p) for p in decay}
    no_decay = [p for _, p in trainable if id(p) not in decay_ids]
    groups = []
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    if decay:
        groups.append({"params": decay, "weight_decay": weight_decay})
    return torch.optim.Adam(groups, lr=learning_rate)


@torch.no_grad()
def accuracy(logits, target, topk=(1, 5)):
    maxk = min(max(topk), logits.size(1))
    pred = logits.topk(maxk, dim=1, largest=True, sorted=True).indices.t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))
    return [
        correct[: min(k, maxk)].reshape(-1).float().sum().mul_(100.0 / target.size(0))
        for k in topk
    ]


class AverageMeter:
    def __init__(self):
        self.total = 0.0
        self.count = 0

    @property
    def avg(self):
        return self.total / self.count if self.count else 0.0

    def update(self, value, count):
        self.total += float(value) * count
        self.count += count


def validate(model, loader, device, max_batches=0):
    model.eval()
    loss_meter, top1_meter, top5_meter = AverageMeter(), AverageMeter(), AverageMeter()
    with torch.no_grad():
        for step, (images, target) in enumerate(loader):
            if max_batches and step >= max_batches:
                break
            images = images.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            logits = model(images)
            loss = F.cross_entropy(logits, target)
            top1, top5 = accuracy(logits, target)
            batch = images.size(0)
            loss_meter.update(loss.item(), batch)
            top1_meter.update(top1.item(), batch)
            top5_meter.update(top5.item(), batch)
    return {"loss": loss_meter.avg, "acc1": top1_meter.avg, "acc5": top5_meter.avg}


def append_history(path, row):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    exists = os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def save_checkpoint(output_dir, state, is_best):
    os.makedirs(output_dir, exist_ok=True)
    torch.save(state, os.path.join(output_dir, "checkpoint.pth.tar"))
    if is_best:
        torch.save(state, os.path.join(output_dir, "model_best.pth.tar"))
