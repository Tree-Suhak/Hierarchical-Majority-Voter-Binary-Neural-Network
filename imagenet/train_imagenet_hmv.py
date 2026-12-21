"""ImageNet ReActNet-18 fine-tuning with a 1-bit conv output (popbin) or HMV operator.

Follows the official ReActNet Step-2 recipe (resnet/2_step2/train.py): Adam, linear LR decay to 0
over --epochs, KD DistributionLoss from a torchvision ResNet-34 teacher, official augmentation
(RandomResizedCrop 0.08 + Lighting 0.1 + flip), DataParallel over the visible GPUs.
Differences: the student starts from --init (a Step-2 or earlier fine-tune checkpoint), the binary
conv operator is --config, HMV thresholds stay fixed (majority), and the batch size can be found
automatically (--auto_batch halves it until one training step fits; the LR is scaled linearly
from --lr_per_512).

Resumes automatically from <save>/checkpoint.pth.tar. Writes <save>/training_history.csv and
<save>/DONE when all epochs are finished.
"""
import argparse
import csv
import os
import sys
import time

import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torchvision.datasets as datasets
import torchvision.models as models
import torchvision.transforms as transforms

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import imagenet_hmv as ih  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--init", required=True, help="checkpoint to start from (official Step-2 or a fine-tune)")
    p.add_argument("--config", required=True, help="popbin | 2L-G64 | 2L-G16 | 3L-G16 ...")
    p.add_argument("--save", required=True)
    p.add_argument("--data", default="/datasets/imagenet")
    p.add_argument("--official", default="/workspace/code/ReActNet_official", help="for utils/ (KD loss, Lighting)")
    p.add_argument("--epochs", type=int, required=True)
    p.add_argument("--batch_size", type=int, default=512, help="total batch (all GPUs); upper bound with --auto_batch")
    p.add_argument("--auto_batch", action="store_true")
    p.add_argument("--lr_per_512", type=float, default=2.5e-3, help="official Step-2 128-epoch LR at batch 512")
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--teacher", default="resnet34")
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--val_batch", type=int, default=0, help="0 = same as training batch")
    p.add_argument("--hmv_checkpoint", type=int, default=-1, help="-1 auto (on for HMV), 0 off, 1 on")
    p.add_argument("--print_freq", type=int, default=200)
    p.add_argument("--max_train_batches", type=int, default=0, help="smoke only")
    p.add_argument("--max_val_batches", type=int, default=0, help="smoke only")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def build_teacher(name):
    try:
        weights = models.get_model_weights(name).DEFAULT
        teacher = models.__dict__[name](weights=weights)
    except Exception:  # older torchvision
        teacher = models.__dict__[name](pretrained=True)
    for p in teacher.parameters():
        p.requires_grad = False
    return teacher.eval()


def build_student(args):
    op, _ = ih.parse_config(args.config)
    model = ih.build(args.config)
    info = ih.load_official(model, ih.load_checkpoint_file(args.init))
    use_ckpt = (op == "hmv") if args.hmv_checkpoint < 0 else bool(args.hmv_checkpoint)
    for _, m in model.binary_convs():
        m.hmv_checkpoint = use_ckpt
        m.threshold_l1.requires_grad = False
        m.threshold_l2.requires_grad = False
    return model, op, info, use_ckpt


def official_param_groups(model, weight_decay):
    # same rule as the official train.py: ndim==4 or 'conv' in name -> weight decay group
    weight, other = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (weight if (p.ndim == 4 or "conv" in name) else other).append(p)
    return [{"params": other}, {"params": weight, "weight_decay": weight_decay}]


def try_step(model, teacher, criterion, batch, device):
    model.train()
    x = torch.randn(batch, 3, 224, 224, device=device)
    with torch.no_grad():
        t = teacher(x)
    loss = criterion(model(x), t)
    loss.backward()
    model.zero_grad(set_to_none=True)
    del x, t, loss


def find_batch(model, teacher, criterion, start, n_gpu, device):
    batch = start
    while batch >= n_gpu:
        try:
            try_step(model, teacher, criterion, batch, device)
            torch.cuda.synchronize()
            # keep a margin: real images + optimizer state + allocator fragmentation
            free = min(torch.cuda.mem_get_info(i)[0] for i in range(n_gpu))
            total = min(torch.cuda.mem_get_info(i)[1] for i in range(n_gpu))
            print("batch probe {}: OK (min free {:.1f}/{:.1f} GiB)".format(batch, free / 2**30, total / 2**30), flush=True)
            return batch
        except RuntimeError as err:
            if "out of memory" not in str(err):
                raise
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            print("batch probe {}: OOM".format(batch), flush=True)
            batch //= 2
    raise RuntimeError("no batch size fits")


def loaders(args, batch, official_utils):
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.08, 1.0)),
        official_utils.Lighting(0.1),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize,
    ])
    val_tf = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(), normalize])
    train = datasets.ImageFolder(os.path.join(args.data, "train"), train_tf)
    val = datasets.ImageFolder(os.path.join(args.data, "val"), val_tf)
    tl = torch.utils.data.DataLoader(train, batch_size=batch, shuffle=True, num_workers=args.workers,
                                     pin_memory=True, drop_last=True, persistent_workers=args.workers > 0)
    vl = torch.utils.data.DataLoader(val, batch_size=args.val_batch or batch, shuffle=False,
                                     num_workers=args.workers, pin_memory=True)
    return tl, vl


@torch.no_grad()
def validate(model, loader, device, max_batches):
    model.eval()
    top1 = top5 = n = 0
    for i, (images, target) in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        images, target = images.to(device, non_blocking=True), target.to(device, non_blocking=True)
        pred = model(images).topk(5, dim=1).indices
        correct = pred.eq(target[:, None])
        top1 += int(correct[:, 0].sum())
        top5 += int(correct.any(dim=1).sum())
        n += target.numel()
    return 100.0 * top1 / n, 100.0 * top5 / n


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        sys.exit("CUDA required")
    torch.manual_seed(args.seed)
    cudnn.benchmark = True
    sys.path.insert(0, args.official)
    from utils import KD_loss  # noqa: E402  (official ReActNet)
    from utils import utils as official_utils  # noqa: E402

    device = torch.device("cuda")
    n_gpu = torch.cuda.device_count()
    os.makedirs(args.save, exist_ok=True)
    print("args", vars(args), flush=True)

    model, op, info, use_ckpt = build_student(args)
    print("student {} op={} init={} {} hmv_checkpoint={}".format(args.config, op, args.init, info, use_ckpt), flush=True)
    if info["zero_binary_weights"]:
        print("WARNING: exact-zero binary weights:", info["zero_binary_weights"], flush=True)
    teacher = nn.DataParallel(build_teacher(args.teacher)).to(device)
    model = nn.DataParallel(model).to(device)
    criterion = KD_loss.DistributionLoss()

    resume_path = os.path.join(args.save, "checkpoint.pth.tar")
    resume = ih.load_checkpoint_file(resume_path) if os.path.exists(resume_path) else None
    if resume is not None:
        batch = int(resume["batch"])
    elif args.auto_batch:
        # the largest power-of-two fraction of --batch_size that runs one step; after an OOM the
        # chosen size is half of a size that failed, which leaves room for real images and Adam state
        batch = find_batch(model, teacher, criterion, args.batch_size, n_gpu, device)
        batch = max(n_gpu, batch // n_gpu * n_gpu)
    else:
        batch = args.batch_size
    lr = args.lr_per_512 * batch / 512.0
    print("batch {} (over {} GPUs)  lr {:.6g}".format(batch, n_gpu, lr), flush=True)

    optimizer = torch.optim.Adam(official_param_groups(model.module, args.weight_decay), lr=lr)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda e: max(0.0, 1.0 - e / args.epochs))
    start_epoch, best = 0, 0.0
    if resume is not None:
        model.module.load_state_dict(resume["state_dict"], strict=True)
        optimizer.load_state_dict(resume["optimizer"])
        scheduler.load_state_dict(resume["scheduler"])
        start_epoch, best = int(resume["epoch"]), float(resume["best_top1_acc"])
        print("resumed at epoch {} (best {:.3f})".format(start_epoch, best), flush=True)

    train_loader, val_loader = loaders(args, batch, official_utils)
    hist = os.path.join(args.save, "training_history.csv")
    if start_epoch == 0 and resume is None:
        acc1, acc5 = validate(model, val_loader, device, args.max_val_batches)
        print("epoch 0 (start) val top1 {:.3f} top5 {:.3f}".format(acc1, acc5), flush=True)
        with open(os.path.join(args.save, "start_eval.txt"), "w") as f:
            f.write("top1 {:.3f} top5 {:.3f}\n".format(acc1, acc5))

    for epoch in range(start_epoch, args.epochs):
        model.train()
        t0 = time.time()
        loss_sum = correct = seen = 0
        cur_lr = optimizer.param_groups[0]["lr"]
        for i, (images, target) in enumerate(train_loader):
            if args.max_train_batches and i >= args.max_train_batches:
                break
            images, target = images.to(device, non_blocking=True), target.to(device, non_blocking=True)
            with torch.no_grad():
                t_logits = teacher(images)
            logits = model(images)
            loss = criterion(logits, t_logits)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            n = images.size(0)
            loss_sum += loss.item() * n
            correct += int((logits.argmax(1) == target).sum())
            seen += n
            if i % args.print_freq == 0:
                el = time.time() - t0
                print("epoch {} [{}/{}] loss {:.4f} train_top1 {:.2f} lr {:.3g} {:.2f} s/it mem {:.1f} GiB".format(
                    epoch, i, len(train_loader), loss_sum / seen, 100.0 * correct / seen, cur_lr,
                    el / (i + 1), torch.cuda.max_memory_allocated() / 2**30), flush=True)
        train_sec = time.time() - t0
        acc1, acc5 = validate(model, val_loader, device, args.max_val_batches)
        scheduler.step()
        is_best = acc1 > best
        best = max(best, acc1)
        state = {"epoch": epoch + 1, "state_dict": model.module.state_dict(), "optimizer": optimizer.state_dict(),
                 "scheduler": scheduler.state_dict(), "best_top1_acc": best, "batch": batch, "config": args.config,
                 "init": args.init, "args": vars(args)}
        torch.save(state, resume_path + ".tmp")
        os.replace(resume_path + ".tmp", resume_path)
        if is_best:
            torch.save(state, os.path.join(args.save, "model_best.pth.tar"))
        row = {"epoch": epoch + 1, "lr": cur_lr, "batch": batch, "train_loss": loss_sum / max(1, seen),
               "train_top1": 100.0 * correct / max(1, seen), "val_top1": acc1, "val_top5": acc5, "best_top1": best,
               "train_sec": round(train_sec, 1), "epoch_sec": round(time.time() - t0, 1)}
        new = not os.path.exists(hist)
        with open(hist, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            if new:
                w.writeheader()
            w.writerow(row)
        print("EPOCH {} val top1 {:.3f} top5 {:.3f} best {:.3f} ({:.0f} s)".format(epoch + 1, acc1, acc5, best, row["epoch_sec"]), flush=True)
    if not args.max_train_batches:
        open(os.path.join(args.save, "DONE"), "w").close()
    print("FINISHED", flush=True)


if __name__ == "__main__":
    main()
