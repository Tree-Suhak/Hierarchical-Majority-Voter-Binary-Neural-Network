#!/usr/bin/env bash
# HMV 학습/평가 (ImageNet, 공식 ReActNet-18). GPU 2장 기준(batch 96, --auto_batch).
#   MODE=A      INIT=<Exact Step-2 ckpt> bash run_imagenet.sh   # A안: Exact -> HMV, 8 epoch
#   MODE=A_PLUS INIT=<A안 model_best>    bash run_imagenet.sh   # A안 +8 epoch, LR 절반
#   MODE=B      INIT=<Step-1 ckpt>       bash run_imagenet.sh   # B안: Step-1 -> HMV, 8 epoch
#   MODE=EVAL   INIT=<ckpt>              bash run_imagenet.sh   # 결정적 FP32 평가 (+ BN 재보정 값)
#   공통: CONFIG=2L-G64(기본) | 2L-G16 | 3L-G8 ..., wd 0, teacher ResNet-34 KD, LR 2.5e-3 @ batch 512 (선형 스케일)
set -euo pipefail
cd "$(dirname "$0")"
MODE="${MODE:?set MODE=A|A_PLUS|B|EVAL}"; INIT="${INIT:?set INIT}"
CONFIG="${CONFIG:-2L-G64}"
DATA="${DATA:-/datasets/imagenet}"
OFFICIAL="${OFFICIAL:-/workspace/code/ReActNet_official}"   # github.com/liuzechun/ReActNet (utils/: KD loss 등)
OUT="${OUT:-./results}"
export PYTHONUNBUFFERED=1
mkdir -p "$OUT" logs
train() {  # train SAVE EPOCHS LR_PER_512
  python3 train_imagenet_hmv.py --init "$INIT" --config "$CONFIG" --epochs "$2" --save "$1" \
    --data "$DATA" --official "$OFFICIAL" --batch_size 96 --auto_batch --lr_per_512 "$3" \
    --weight_decay 0 --workers 32 2>&1 | tee -a "logs/$(basename "$1").log"
}
case "$MODE" in
  A)      train "$OUT/A_${CONFIG}_ep8_wd0" 8 2.5e-3 ;;
  A_PLUS) train "$OUT/A_${CONFIG}_plus8_lrhalf" 8 1.25e-3 ;;
  B)      train "$OUT/B_${CONFIG}_ep8_wd0" 8 2.5e-3 ;;
  EVAL)   python3 eval_imagenet_hmv.py --checkpoint "$INIT" --configs "$CONFIG" --data "$DATA" --gpu 0 \
            --out "$OUT/eval_$(basename "$(dirname "$INIT")").jsonl" ;;
  *) echo "MODE는 A | A_PLUS | B | EVAL"; exit 1 ;;
esac
