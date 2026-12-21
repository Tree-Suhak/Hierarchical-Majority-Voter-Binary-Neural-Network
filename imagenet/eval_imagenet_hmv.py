"""Evaluate an official ReActNet-18 Step-2 checkpoint with its binary convs replaced by
exact / PopBin / HMV, without training, before and after BN recalibration.

One JSON line per config is appended to --out as soon as that config finishes.
On CUDA OOM the HMV batch size is halved and the config restarts (up to 3 times).
"""
import argparse
import json
import os
import random
import time

import torch
import torch.nn as nn
import torchvision.datasets as datasets
import torchvision.transforms as transforms

import imagenet_hmv as ih


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data", default="/datasets/imagenet")
    p.add_argument("--configs", default="exact,popbin,2L-G16,3L-G16,3L-G8")
    p.add_argument("--gpu", type=int, default=0, help="-1 = CPU (tests only)")
    p.add_argument("--batch_size", type=int, default=250, help="exact/popbin batch")
    p.add_argument("--hmv_batch", type=int, default=50, help="HMV batch (halved on OOM)")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--recal_batches", type=int, default=200)
    p.add_argument("--recal_batch", type=int, default=64)
    p.add_argument("--max_val_batches", type=int, default=0, help="0 = whole val set (smoke: e.g. 3)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fast", action="store_true", help="allow TF32/cudnn.benchmark (default: deterministic FP32)")
    p.add_argument("--out", required=True)
    return p.parse_args()


NORMALIZE = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
VAL_TF = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(), NORMALIZE])


def val_loader(args, batch):
    ds = datasets.ImageFolder(os.path.join(args.data, "val"), VAL_TF)
    if args.max_val_batches:
        # smoke: evenly strided subset so every class is represented (val folders are sorted by class)
        n = min(len(ds), args.max_val_batches * batch)
        ds = torch.utils.data.Subset(ds, list(range(0, len(ds), len(ds) // n))[:n])
    return torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=False, num_workers=args.workers, pin_memory=True)


def recal_loader(args, batch):
    # Train images with the val transform; the same fixed random subset (recal_batches * recal_batch images)
    # for every config. The loader batch follows the config's batch so HMV does not run out of memory.
    ds = datasets.ImageFolder(os.path.join(args.data, "train"), VAL_TF)
    n = min(len(ds), args.recal_batches * args.recal_batch)
    idx = random.Random(args.seed).sample(range(len(ds)), n)
    return torch.utils.data.DataLoader(torch.utils.data.Subset(ds, idx), batch_size=min(batch, args.recal_batch),
                                       shuffle=False, num_workers=args.workers, pin_memory=True)


@torch.no_grad()
def evaluate(model, loader, device, max_batches):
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
    return 100.0 * top1 / n, 100.0 * top5 / n, n


@torch.no_grad()
def recalibrate_bn(model, loader, device, max_batches):
    bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    for bn in bns:
        bn.reset_running_stats()
        bn.momentum = None  # cumulative average over all recalibration batches
    model.train()
    seen = 0
    for i, (images, _) in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        model(images.to(device, non_blocking=True))
        seen += images.size(0)
    model.eval()
    return len(bns), seen


def run_config(name, args, checkpoint, device, hmv_batch):
    op, _ = ih.parse_config(name)
    model = ih.build(name)
    info = ih.load_official(model, checkpoint)
    model.to(device)
    batch = args.batch_size if op != "hmv" else hmv_batch
    row = {"config": name, "op": op, "batch": batch, **info}
    t0 = time.time()
    row["acc1"], row["acc5"], row["val_images"] = evaluate(model, val_loader(args, batch), device, args.max_val_batches)
    row["eval_sec"] = round(time.time() - t0, 1)
    print("{:7s} no-train          top1 {:.3f} top5 {:.3f} ({} imgs, {:.0f}s)".format(name, row["acc1"], row["acc5"], row["val_images"], row["eval_sec"]), flush=True)
    if op != "exact":
        t0 = time.time()
        nb, seen = recalibrate_bn(model, recal_loader(args, batch), device, 0)
        row["bn_layers"], row["recal_images"] = nb, seen
        row["acc1_bnrecal"], row["acc5_bnrecal"], _ = evaluate(model, val_loader(args, batch), device, args.max_val_batches)
        row["recal_eval_sec"] = round(time.time() - t0, 1)
        print("{:7s} BN recal ({} imgs)  top1 {:.3f} top5 {:.3f} ({:.0f}s)".format(name, seen, row["acc1_bnrecal"], row["acc5_bnrecal"], row["recal_eval_sec"]), flush=True)
    return row


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    if not args.fast:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda", args.gpu) if args.gpu >= 0 else torch.device("cpu")
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    print("device {} ({}), deterministic FP32 = {}".format(device, gpu_name, not args.fast), flush=True)
    checkpoint = ih.load_checkpoint_file(args.checkpoint)
    print("checkpoint epoch {} best_top1 {}".format(checkpoint.get("epoch"), checkpoint.get("best_top1_acc")), flush=True)
    for name in [c.strip() for c in args.configs.split(",") if c.strip()]:
        hmv_batch = args.hmv_batch
        for attempt in range(4):
            try:
                row = run_config(name, args, checkpoint, device, hmv_batch)
                break
            except RuntimeError as err:  # torch.cuda.OutOfMemoryError subclasses RuntimeError
                if "out of memory" not in str(err):
                    raise
                torch.cuda.empty_cache()
                if attempt == 3:
                    raise
                hmv_batch = max(1, hmv_batch // 2)
                print("{}: CUDA OOM -> retry with hmv_batch {}".format(name, hmv_batch), flush=True)
        if device.type == "cuda":
            row["peak_mem_gib"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 2)
            torch.cuda.reset_peak_memory_stats(device)
        with open(args.out, "a") as f:
            f.write(json.dumps(row) + "\n")
        if device.type == "cuda":
            torch.cuda.empty_cache()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
