#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-/workspace/datasets/cifar10}"
OBJECTIVE="${OBJECTIVE:-kd}"
KD_TEMPERATURE="${KD_TEMPERATURE:-1}"
KD_ALPHA="${KD_ALPHA:-0.5}"
TEACHER_BACKEND="${TEACHER_BACKEND:-huyvnphan}"
TEACHER_CHECKPOINT="${TEACHER_CHECKPOINT:-}"
RUN_TAG="${RUN_TAG:-${OBJECTIVE}_t${KD_TEMPERATURE}}"
RESUME="${RESUME:-}"

if [[ "$OBJECTIVE" != "ce" && -z "$TEACHER_CHECKPOINT" ]]; then
  echo "Set TEACHER_CHECKPOINT for KD/hybrid training" >&2
  exit 2
fi

mkdir -p logs
RESUME_ARGS=()
if [[ -n "$RESUME" ]]; then
  RESUME_ARGS=(--resume "$RESUME")
fi
python3 train_cifar10.py \
  --data "$DATA_ROOT" \
  --objective "$OBJECTIVE" \
  --teacher_checkpoint "$TEACHER_CHECKPOINT" \
  --teacher_backend "$TEACHER_BACKEND" \
  --save "./models_cifar10_${RUN_TAG}" \
  --epochs 256 \
  --batch_size 128 \
  --workers 8 \
  --learning_rate 0.001 \
  --weight_decay 1e-5 \
  --kd_alpha "$KD_ALPHA" \
  --kd_temperature "$KD_TEMPERATURE" \
  --label_smooth 0.1 \
  "${RESUME_ARGS[@]}" \
  2>&1 | tee "logs/cifar10_${RUN_TAG}.log"
