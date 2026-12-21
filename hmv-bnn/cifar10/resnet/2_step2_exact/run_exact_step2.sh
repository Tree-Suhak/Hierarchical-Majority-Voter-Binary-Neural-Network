#!/usr/bin/env bash
# Exact Step-2 (공식 ReActNet Step-2: 가중치 α·sign(w), conv 출력은 popcount 다비트 그대로)
#   GPU=<번호> bash run_exact_step2.sh
#   Step-1 체크포인트에서 시작, 256 epoch, batch 128, Adam lr 1e-3, wd 0, KD
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
R="$(cd "$HERE/.." && pwd)"
TEACHER_REPO="${TEACHER_REPO:-/workspace/PyTorch_CIFAR10}"
DATA="${DATA_ROOT:-/workspace/datasets/cifar10}"
STEP1="${STEP1_CKPT:-$R/1_step1/models_cifar10_kd_t1/model_best.pth.tar}"
SAVE=./models_cifar10_exact_kd_t1
export CUDA_VISIBLE_DEVICES="${GPU:?set GPU}" PYTHONPATH="$TEACHER_REPO:${PYTHONPATH:-}" PYTHONUNBUFFERED=1
cd "$HERE"; mkdir -p logs
RESUME=(); [ -f "$SAVE/checkpoint.pth.tar" ] && RESUME=(--resume "$SAVE/checkpoint.pth.tar")
python3 train_cifar10_exact.py \
  --data "$DATA" --objective kd --teacher_checkpoint "$TEACHER_REPO/cifar10_models/state_dicts/resnet18.pt" \
  --teacher_backend huyvnphan --init_checkpoint "$STEP1" --save "$SAVE" \
  --epochs 256 --batch_size 128 --workers 8 --learning_rate 0.001 --weight_decay 0 \
  --kd_alpha 0.5 --kd_temperature 1 --label_smooth 0.1 "${RESUME[@]}" 2>&1 | tee -a logs/exact_step2.log
