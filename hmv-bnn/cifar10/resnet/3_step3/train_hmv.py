import argparse
import os
import sys
import time

import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from birealnet_hmv import birealnet18
from experiment_utils import (
    AverageMeter,
    LabelSmoothingCrossEntropy,
    accuracy,
    append_csv,
    build_cifar_loaders,
    checkpoint_state_dict,
    dataset_spec,
    load_checkpoint,
    save_checkpoint,
    set_seed,
    strip_module_prefix,
    unwrap,
    write_json,
    write_rows_csv,
)


def parse_args():
    parser = argparse.ArgumentParser("Bi-RealNet PopBin -> G64 HMV stage-3 QAT")
    parser.add_argument("--data", required=True, help="dataset root containing the extracted CIFAR files")
    parser.add_argument("--dataset", choices=("cifar10", "cifar100"), default="cifar100")
    parser.add_argument("--resume", required=True, help="trained 2_step2 PopBin checkpoint")
    parser.add_argument(
        "--init_kind",
        choices=("step2", "step1", "exact_step2"),
        default="step2",
        help="what --resume is: step2 = 1-bit-output Step-2 (default, unchanged); "
        "step1 = Step-1 (real weights) for 2-step training (B); exact_step2 = official popcount Step-2 (C). "
        "step1/exact_step2 have no majority_voter.alpha -> it starts at 1.",
    )
    parser.add_argument("--hmv_resume", default="", help="optional stage-3 checkpoint to continue")
    parser.add_argument(
        "--continue_run",
        action="store_true",
        help="also restore epoch/optimizer/scheduler; omit when moving threshold stage to full stage",
    )
    parser.add_argument("--save", default="./models_hmv_g64_spatial")
    parser.add_argument("--objective", choices=("kd", "ce", "hybrid"), default="kd")
    parser.add_argument("--teacher_checkpoint", default="")
    parser.add_argument(
        "--teacher_backend",
        choices=("pytorch_cifar100", "huyvnphan"),
        default="pytorch_cifar100",
    )
    parser.add_argument(
        "--kd_alpha",
        type=float,
        default=0.5,
        help="KD fraction for hybrid loss: (1-alpha)*CE + alpha*KD",
    )
    parser.add_argument("--kd_temperature", type=float, default=1.0)
    parser.add_argument("--stage", choices=("threshold", "full"), default="threshold")
    parser.add_argument("--train_l1_threshold", type=int, choices=(0, 1), default=1)
    parser.add_argument("--train_l2_threshold", type=int, choices=(0, 1), default=1)
    parser.add_argument("--group_size", type=int, default=64)
    parser.add_argument("--wiring", choices=("spatial", "channel"), default="spatial")
    parser.add_argument("--levels", type=int, choices=(2, 3), default=2, help="HMV levels (3 = local -> chunk -> count)")
    parser.add_argument("--chunk_size", type=int, default=64, help="chunk width W for --levels 3")
    parser.add_argument("--hmv_checkpoint", action="store_true", help="recompute HMV intermediates in backward (saves GPU memory, identical results)")
    parser.add_argument("--output_chunk", type=int, default=1, help="reserved for interface compatibility")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=256)
    parser.add_argument("--learning_rate", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--label_smooth", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--print_freq", type=int, default=100)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--max_train_batches", type=int, default=0)
    parser.add_argument("--max_val_batches", type=int, default=0)
    parser.add_argument(
        "--threshold_lr_mult",
        type=float,
        default=1.0,
        help="LR multiplier for threshold_l1/threshold_l2 (own param group, no weight decay). "
        "1.0 keeps the original optimizer layout exactly.",
    )
    return parser.parse_args()


def make_model(args):
    spec = dataset_spec(args.dataset)
    return birealnet18(
        num_classes=spec["num_classes"],
        hmv_config={
            "hmv_group_size": args.group_size,
            "hmv_wiring": args.wiring,
            "hmv_enabled": True,
            "output_chunk": args.output_chunk,
            "hmv_levels": args.levels,
            "hmv_chunk_size": args.chunk_size,
            "hmv_checkpoint": args.hmv_checkpoint,
        },
    )


def configure_trainable_parameters(model, args):
    if args.stage == "full":
        for parameter in model.parameters():
            parameter.requires_grad = True
    else:
        for parameter in model.parameters():
            parameter.requires_grad = False

    for _, module in model.binary_convs():
        module.threshold_l1.requires_grad = bool(args.train_l1_threshold)
        module.threshold_l2.requires_grad = bool(args.train_l2_threshold)

    trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    if not trainable:
        raise ValueError("no trainable parameters selected")
    return trainable


def build_optimizer(model, args):
    trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    # ndim==4 matches the official ReActNet grouping. NOTE: it also catches
    # LearnableBias.bias and MajorityVoter.alpha (shape (1,C,1,1)), exactly as
    # official ReActNet does. Official Step-2 (weight-binary stage) uses
    # --weight_decay 0, which makes this grouping irrelevant.
    decay = [p for _, p in trainable if p.ndim == 4]
    decay_ids = {id(p) for p in decay}
    no_decay = [p for _, p in trainable if id(p) not in decay_ids]
    groups = []
    if args.threshold_lr_mult != 1.0:
        threshold_ids = set()
        for _, module in unwrap(model).binary_convs():
            for p in (module.threshold_l1, module.threshold_l2):
                if p.requires_grad:
                    threshold_ids.add(id(p))
        thresholds = [p for p in no_decay if id(p) in threshold_ids]
        no_decay = [p for p in no_decay if id(p) not in threshold_ids]
    else:
        thresholds = []
    # Keep the base-LR groups first so param_groups[0]["lr"] (logged per epoch) stays the base LR.
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    if decay:
        groups.append({"params": decay, "weight_decay": args.weight_decay})
    if thresholds:
        groups.append({
            "params": thresholds,
            "weight_decay": 0.0,
            "lr": args.learning_rate * args.threshold_lr_mult,
        })
    for index, group in enumerate(groups):
        print(
            "param_group[{}] tensors={} elements={} lr={} weight_decay={}".format(
                index,
                len(group["params"]),
                sum(p.numel() for p in group["params"]),
                group.get("lr", args.learning_rate),
                group["weight_decay"],
            ),
            flush=True,
        )
    return torch.optim.Adam(groups, lr=args.learning_rate)


def _replace_teacher_classifier(teacher, num_classes):
    for name in ("linear", "fc", "classifier"):
        layer = getattr(teacher, name, None)
        if isinstance(layer, nn.Linear):
            if layer.out_features != num_classes:
                setattr(teacher, name, nn.Linear(layer.in_features, num_classes))
            return teacher
    raise RuntimeError("could not find a Linear teacher classifier named linear/fc/classifier")


def build_teacher(path, device, num_classes, backend):
    if not path:
        raise ValueError("--teacher_checkpoint is required when --objective kd or hybrid")
    if backend == "pytorch_cifar100":
        from pytorch_cifar100.models import resnet

        teacher = _replace_teacher_classifier(resnet.resnet18(), num_classes)
    elif backend == "huyvnphan":
        # Add the cloned PyTorch_CIFAR10 repository to PYTHONPATH before use.
        from cifar10_models.resnet import resnet18

        teacher = resnet18(pretrained=False, num_classes=num_classes)
    else:
        raise ValueError("unsupported teacher backend: {}".format(backend))
    checkpoint = torch.load(path, map_location=device)
    state = strip_module_prefix(checkpoint_state_dict(checkpoint))
    incompatible = teacher.load_state_dict(state, strict=False)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            "teacher checkpoint mismatch: missing={} unexpected={}".format(
                incompatible.missing_keys, incompatible.unexpected_keys
            )
        )
    teacher.to(device).eval()
    for parameter in teacher.parameters():
        parameter.requires_grad = False
    return teacher


def distribution_loss(student_logits, teacher_logits, temperature=1.0):
    if temperature <= 0:
        raise ValueError("--kd_temperature must be positive")
    teacher_prob = torch.softmax(teacher_logits.detach() / temperature, dim=1)
    student_log_prob = torch.log_softmax(student_logits / temperature, dim=1)
    return torch.mean(torch.sum(-teacher_prob * student_log_prob, dim=1)) * temperature**2


def run_train_epoch(loader, model, teacher, criterion_ce, optimizer, device, epoch, args):
    model.train()
    if args.stage == "threshold":
        # Threshold-only means exactly that: do not silently adapt BatchNorm buffers.
        for module in model.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()
    if teacher is not None:
        teacher.eval()
    loss_meter = AverageMeter()
    ce_loss_meter = AverageMeter()
    kd_loss_meter = AverageMeter()
    top1_meter = AverageMeter()
    top5_meter = AverageMeter()
    started = time.time()

    for step, (images, target) in enumerate(loader):
        if args.max_train_batches and step >= args.max_train_batches:
            break
        images = images.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        logits = model(images)
        ce_loss = criterion_ce(logits, target)
        kd_loss = None
        if args.objective in ("kd", "hybrid"):
            with torch.no_grad():
                teacher_logits = teacher(images)
            kd_loss = distribution_loss(logits, teacher_logits, args.kd_temperature)
        if args.objective == "kd":
            loss = kd_loss
        elif args.objective == "hybrid":
            loss = (1.0 - args.kd_alpha) * ce_loss + args.kd_alpha * kd_loss
        else:
            loss = ce_loss

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        unwrap(model).clamp_thresholds_()

        acc1, acc5 = accuracy(logits, target)
        batch = images.size(0)
        loss_meter.update(loss.item(), batch)
        ce_loss_meter.update(ce_loss.item(), batch)
        if kd_loss is not None:
            kd_loss_meter.update(kd_loss.item(), batch)
        top1_meter.update(acc1.item(), batch)
        top5_meter.update(acc5.item(), batch)
        if step % args.print_freq == 0:
            print(
                "Epoch [{:03d}] [{:04d}/{:04d}] loss {:.4f} acc1 {:.3f} acc5 {:.3f}".format(
                    epoch, step, len(loader), loss_meter.avg, top1_meter.avg, top5_meter.avg
                ),
                flush=True,
            )
    return {
        "loss": loss_meter.avg,
        "ce_loss": ce_loss_meter.avg,
        "kd_loss": kd_loss_meter.avg if kd_loss_meter.count else "",
        "acc1": top1_meter.avg,
        "acc5": top5_meter.avg,
        "elapsed_sec": time.time() - started,
    }


@torch.no_grad()
def validate(loader, model, criterion, device, args):
    model.eval()
    loss_meter = AverageMeter()
    top1_meter = AverageMeter()
    top5_meter = AverageMeter()
    for step, (images, target) in enumerate(loader):
        if args.max_val_batches and step >= args.max_val_batches:
            break
        images = images.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, target)
        acc1, acc5 = accuracy(logits, target)
        batch = images.size(0)
        loss_meter.update(loss.item(), batch)
        top1_meter.update(acc1.item(), batch)
        top5_meter.update(acc5.item(), batch)
    print("Validation acc1 {:.3f} acc5 {:.3f}".format(top1_meter.avg, top5_meter.avg), flush=True)
    return {"loss": loss_meter.avg, "acc1": top1_meter.avg, "acc5": top5_meter.avg}


def export_thresholds(model, output_dir, epoch):
    rows = unwrap(model).threshold_rows()
    write_rows_csv(os.path.join(output_dir, "thresholds_latest.csv"), rows)
    write_json(
        os.path.join(output_dir, "thresholds_latest.json"),
        {"epoch": epoch, "layers": rows},
    )


def load_init_checkpoint(model, path, kind):
    """Load a Step-1 or exact Step-2 checkpoint into the HMV model.

    Only threshold_l1/threshold_l2 and majority_voter.alpha may be missing
    (they do not exist in those models); every other key must match exactly.
    """
    checkpoint = torch.load(path, map_location="cpu")
    state_dict = strip_module_prefix(checkpoint_state_dict(checkpoint))
    incompatible = model.load_state_dict(state_dict, strict=False)
    allowed = ("threshold_l1", "threshold_l2", "majority_voter.alpha")
    missing = [k for k in incompatible.missing_keys if not k.endswith(allowed)]
    unexpected = list(incompatible.unexpected_keys)
    if missing or unexpected:
        raise RuntimeError("{} checkpoint mismatch: missing={} unexpected={}".format(kind, missing, unexpected))
    n_alpha = sum(1 for k in incompatible.missing_keys if k.endswith("majority_voter.alpha"))
    weights = {k: v for k, v in state_dict.items() if k.endswith("binary_conv.weight")}
    zeros = sum(int((v == 0).sum()) for v in weights.values())
    print(
        "loaded {} checkpoint for HMV: binary_conv weights={} alpha initialised to 1 in {} layers, exact-zero weights={}".format(
            kind, len(weights), n_alpha, zeros
        ),
        flush=True,
    )
    if len(weights) != n_alpha:
        raise RuntimeError("expected alpha missing for every binary conv when init_kind={}".format(kind))
    return checkpoint


def main():
    args = parse_args()
    if not 0.0 <= args.kd_alpha <= 1.0:
        raise ValueError("--kd_alpha must be in [0, 1]")
    if args.kd_temperature <= 0:
        raise ValueError("--kd_temperature must be positive")
    print("args = {}".format(args), flush=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for full HMV QAT")
    device = torch.device("cuda")
    set_seed(args.seed)
    cudnn.benchmark = False
    cudnn.deterministic = True

    print(
        "deterministic_algorithms={} "
        "cudnn_benchmark={} "
        "cudnn_deterministic={}".format(
            torch.are_deterministic_algorithms_enabled(),
            cudnn.benchmark,
            cudnn.deterministic,
        ),
        flush=True,
    )

    model = make_model(args)
    if args.init_kind == "step2":
        stage2 = load_checkpoint(model, args.resume, device="cpu", allow_missing_thresholds=True)
    else:
        stage2 = load_init_checkpoint(model, args.resume, args.init_kind)
    print(
        "loaded 2_step2 checkpoint epoch={} best_top1_acc={}".format(
            stage2.get("epoch", "unknown") if isinstance(stage2, dict) else "unknown",
            stage2.get("best_top1_acc", "unknown") if isinstance(stage2, dict) else "unknown",
        ),
        flush=True,
    )
    start_epoch = 0
    best_acc1 = 0.0
    configure_trainable_parameters(model, args)
    optimizer = build_optimizer(model, args)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda completed: max(0.0, 1.0 - completed / max(1, args.epochs))
    )

    if args.hmv_resume:
        checkpoint = load_checkpoint(model, args.hmv_resume, device="cpu")
        if args.continue_run:
            start_epoch = int(checkpoint.get("epoch", 0))
            best_acc1 = float(checkpoint.get("best_top1_acc", 0.0))
            if "optimizer" in checkpoint:
                optimizer.load_state_dict(checkpoint["optimizer"])
            if "scheduler" in checkpoint:
                scheduler.load_state_dict(checkpoint["scheduler"])
            print("continued HMV run at epoch {}".format(start_epoch), flush=True)
        else:
            print("initialized new stage from HMV checkpoint; optimizer and epoch reset", flush=True)

    model.to(device)
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)

    spec = dataset_spec(args.dataset)
    teacher = (
        build_teacher(
            args.teacher_checkpoint, device, spec["num_classes"], args.teacher_backend
        )
        if args.objective in ("kd", "hybrid")
        else None
    )
    train_loader, val_loader = build_cifar_loaders(
        args.dataset,
        args.data,
        args.batch_size,
        args.workers,
        args.download,
        train=True,
        seed=args.seed,
    )
    criterion_ce = LabelSmoothingCrossEntropy(spec["num_classes"], args.label_smooth).to(device)
    criterion_val = nn.CrossEntropyLoss().to(device)
    os.makedirs(args.save, exist_ok=True)
    export_thresholds(model, args.save, start_epoch)

    for epoch in range(start_epoch, args.epochs):
        print("learning_rate: {}".format(optimizer.param_groups[0]["lr"]), flush=True)
        train_result = run_train_epoch(
            train_loader, model, teacher, criterion_ce, optimizer, device, epoch, args
        )
        val_result = validate(val_loader, model, criterion_val, device, args)
        scheduler.step()
        is_best = val_result["acc1"] > best_acc1
        best_acc1 = max(best_acc1, val_result["acc1"])
        state = {
            "epoch": epoch + 1,
            "state_dict": unwrap(model).state_dict(),
            "best_top1_acc": best_acc1,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "hmv_config": {
                "group_size": args.group_size,
                "wiring": args.wiring,
                "levels": args.levels,
                "chunk_size": args.chunk_size,
                "stage": args.stage,
                "objective": args.objective,
                "dataset": args.dataset,
                "num_classes": spec["num_classes"],
                "kd_alpha": args.kd_alpha,
                "kd_temperature": args.kd_temperature,
                "teacher_backend": args.teacher_backend,
            },
            "args": vars(args),
        }
        save_checkpoint(state, args.save, is_best=is_best)
        export_thresholds(model, args.save, epoch + 1)
        row = {
            "epoch": epoch + 1,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "train_loss": train_result["loss"],
            "train_ce_loss": train_result["ce_loss"],
            "train_kd_loss": train_result["kd_loss"],
            "train_acc1": train_result["acc1"],
            "train_acc5": train_result["acc5"],
            "val_loss": val_result["loss"],
            "val_acc1": val_result["acc1"],
            "val_acc5": val_result["acc5"],
            "best_acc1": best_acc1,
            "elapsed_sec": train_result["elapsed_sec"],
        }
        append_csv(os.path.join(args.save, "training_history.csv"), row)
        print(
            "epoch {} val_acc1 {:.3f} best {:.3f}".format(epoch + 1, val_result["acc1"], best_acc1),
            flush=True,
        )


if __name__ == "__main__":
    main()
