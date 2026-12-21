import argparse
import os
import sys

import torch
import torch.backends.cudnn as cudnn

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
RESNET_DIR = os.path.dirname(THIS_DIR)
if RESNET_DIR not in sys.path:
    sys.path.insert(0, RESNET_DIR)

import importlib.util
_spec = importlib.util.spec_from_file_location('birealnet_exact', os.path.join(THIS_DIR, 'birealnet_exact.py'))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
birealnet18 = _mod.birealnet18
from cifar10_train_utils import (
    AverageMeter,
    accuracy,
    append_history,
    build_adam,
    build_teacher,
    cifar10_loaders,
    load_weights,
    objective_loss,
    save_checkpoint,
    set_seed,
    validate,
)


def parse_args():
    parser = argparse.ArgumentParser("CIFAR-10 Exact Step-2 (official ReActNet, popcount output)")
    parser.add_argument("--data", default="/workspace/datasets/cifar10")
    parser.add_argument("--objective", choices=("kd", "ce", "hybrid"), default="kd")
    parser.add_argument("--teacher_checkpoint", default="")
    parser.add_argument(
        "--teacher_backend", choices=("pytorch_cifar100", "huyvnphan"), default="huyvnphan"
    )
    parser.add_argument("--init_checkpoint", required=True, help="CIFAR-10 Step-1 model_best")
    parser.add_argument("--save", default="./models_cifar10_kd_t1")
    parser.add_argument("--resume", default="", help="checkpoint.pth.tar from this same Step-2 run")
    parser.add_argument("--epochs", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--kd_alpha", type=float, default=0.5)
    parser.add_argument("--kd_temperature", type=float, default=1.0)
    parser.add_argument("--label_smooth", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--print_freq", type=int, default=100)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--max_train_batches", type=int, default=0)
    parser.add_argument("--max_val_batches", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.objective in ("kd", "hybrid") and not args.teacher_checkpoint:
        raise ValueError("--teacher_checkpoint is required for kd/hybrid")
    if args.kd_temperature <= 0 or not 0.0 <= args.kd_alpha <= 1.0:
        raise ValueError("invalid KD temperature/alpha")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required")
    set_seed(args.seed)
    cudnn.benchmark = True
    device = torch.device("cuda")

    teacher = None
    if args.objective in ("kd", "hybrid"):
        teacher = build_teacher(10, args.teacher_backend)
        load_weights(teacher, args.teacher_checkpoint, strict=True)
        teacher.to(device).eval()
        for parameter in teacher.parameters():
            parameter.requires_grad = False

    model = birealnet18(num_classes=10)
    # Exact Step-2 has exactly the Step-1 parameters (binary_conv.weight keeps its name/shape).
    load_weights(model, args.init_checkpoint, strict=True)
    n_bconv = sum(1 for k in model.state_dict() if k.endswith("binary_conv.weight"))
    print("exact step2: binary convs={} (expected 16)".format(n_bconv), flush=True)
    model.to(device)
    train_loader, test_loader = cifar10_loaders(
        args.data, args.batch_size, args.workers, download=args.download
    )
    optimizer = build_adam(model, args.learning_rate, args.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda completed: max(0.0, 1.0 - completed / max(1, args.epochs))
    )
    start_epoch = 0
    best = 0.0
    if args.resume:
        checkpoint = load_weights(model, args.resume, strict=True)
        if not isinstance(checkpoint, dict):
            raise RuntimeError("resume checkpoint must contain epoch/optimizer/scheduler metadata")
        saved_objective = checkpoint.get("objective")
        if saved_objective and saved_objective != args.objective:
            raise RuntimeError("resume objective mismatch: {} != {}".format(saved_objective, args.objective))
        start_epoch = int(checkpoint.get("epoch", 0))
        best = float(checkpoint.get("best_top1_acc", 0.0))
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        print("resumed Exact Step-2 at epoch {}".format(start_epoch), flush=True)

    for epoch in range(start_epoch, args.epochs):
        model.train()
        total_meter, ce_meter, kd_meter = AverageMeter(), AverageMeter(), AverageMeter()
        top1_meter = AverageMeter()
        for step, (images, target) in enumerate(train_loader):
            if args.max_train_batches and step >= args.max_train_batches:
                break
            images = images.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            logits = model(images)
            teacher_logits = None
            if teacher is not None:
                with torch.no_grad():
                    teacher_logits = teacher(images)
            loss, ce_loss, kd_loss = objective_loss(
                args.objective, logits, target, teacher_logits,
                args.kd_alpha, args.kd_temperature, args.label_smooth,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            batch = images.size(0)
            total_meter.update(loss.item(), batch)
            ce_meter.update(ce_loss.item(), batch)
            if kd_loss is not None:
                kd_meter.update(kd_loss.item(), batch)
            top1_meter.update(accuracy(logits, target, (1,))[0].item(), batch)
            if step % args.print_freq == 0:
                print(
                    "Epoch [{:03d}] [{:04d}/{:04d}] loss {:.4f} acc1 {:.3f}".format(
                        epoch, step, len(train_loader), total_meter.avg, top1_meter.avg
                    ), flush=True,
                )

        result = validate(model, test_loader, device, max_batches=args.max_val_batches)
        is_best = result["acc1"] > best
        best = max(best, result["acc1"])
        scheduler.step()
        state = {
            "epoch": epoch + 1, "state_dict": model.state_dict(), "best_top1_acc": best,
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "dataset": "cifar10", "stage": "step2_exact", "objective": args.objective,
            "kd_temperature": args.kd_temperature, "kd_alpha": args.kd_alpha, "args": vars(args),
        }
        save_checkpoint(args.save, state, is_best)
        append_history(
            os.path.join(args.save, "training_history.csv"),
            {
                "epoch": epoch + 1, "learning_rate": optimizer.param_groups[0]["lr"],
                "train_loss": total_meter.avg, "train_ce_loss": ce_meter.avg,
                "train_kd_loss": kd_meter.avg if kd_meter.count else "",
                "train_acc1": top1_meter.avg, "test_acc1": result["acc1"],
                "test_acc5": result["acc5"], "best_acc1": best,
            },
        )
        print("epoch {} test {:.3f} best {:.3f}".format(epoch + 1, result["acc1"], best), flush=True)


if __name__ == "__main__":
    main()
