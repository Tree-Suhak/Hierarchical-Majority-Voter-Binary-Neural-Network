#!/usr/bin/env bash
# HMV 학습 (CIFAR-10, ReActNet-18)
#   GPU=<번호|UUID> bash run_ab.sh PATH NAME GROUP LEVELS SEED [EPOCHS]
#   PATH=A : Exact Step-2 체크포인트 -> HMV로 교체 후 재학습 (Step-3)
#   PATH=B : Step-1 체크포인트 -> 이진 가중치와 HMV를 함께 학습 (Step-2 자리)
#   예) GPU=0 bash run_ab.sh A 2L_G64 64 2 1
#       GPU=0 bash run_ab.sh B 3L_G8  8  3 1
#   공통 설정: wd 0, batch 32, Adam lr 1e-3, KD(ResNet-18 teacher), T1/T2 고정(다수결), channel 배선
#   같은 NAME으로 다시 실행하면 checkpoint.pth.tar에서 이어서 학습, 끝나면 DONE 파일 생성
set -u
P=$1; NAME=$2; G=$3; L=$4; SEED=$5; EP=${6:-64}
HERE="$(cd "$(dirname "$0")" && pwd)"
R="${ROOT:-$(cd "$HERE/.." && pwd)}"                       # .../cifar10/resnet
TEACHER_REPO="${TEACHER_REPO:-/workspace/PyTorch_CIFAR10}"  # github.com/huyvnphan/PyTorch_CIFAR10
DATA="${DATA_ROOT:-/workspace/datasets/cifar10}"
TEACHER="$TEACHER_REPO/cifar10_models/state_dicts/resnet18.pt"
STEP1="${STEP1_CKPT:-$R/1_step1/models_cifar10_kd_t1/model_best.pth.tar}"
EXACT="${EXACT_CKPT:-$R/2_step2_exact/models_cifar10_exact_kd_t1/model_best.pth.tar}"
cd "$R/3_step3" || exit 1
export CUDA_VISIBLE_DEVICES="${GPU:?set GPU}"
export PYTHONPATH="$TEACHER_REPO:${PYTHONPATH:-}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
case "$P" in
  A) INIT=$EXACT; KIND=exact_step2 ;;
  B) INIT=$STEP1; KIND=step1 ;;
  *) echo "STOP: PATH는 A 또는 B"; exit 1 ;;
esac
S=./models_v8_${P}_${NAME}
for f in "$INIT" "$TEACHER"; do [ -f "$f" ] || { echo "STOP: 없음 $f"; exit 1; }; done
[ -d "$DATA" ] || { echo "STOP: 없음 $DATA"; exit 1; }
[ -f "$S/DONE" ] && { echo "STOP: $S 이미 완료"; exit 1; }
CK=(); [ "$G" -le 16 ] && CK=(--hmv_checkpoint)
CONT=(); [ -f "$S/checkpoint.pth.tar" ] && CONT=(--hmv_resume "$S/checkpoint.pth.tar" --continue_run)
mkdir -p logs
echo "[$(date '+%F %T')] START $P/$NAME G=$G L=$L seed=$SEED ep=$EP gpu=$GPU init=$INIT ${CONT[*]}"
PYTHONHASHSEED=$SEED python3 train_hmv.py \
  --dataset cifar10 --data "$DATA" --resume "$INIT" --init_kind "$KIND" \
  --objective kd --teacher_backend huyvnphan --teacher_checkpoint "$TEACHER" \
  --kd_alpha 0.5 --kd_temperature 1 --stage full \
  --group_size "$G" --levels "$L" --wiring channel --output_chunk 1 \
  --batch_size 32 --workers 8 --learning_rate 0.001 \
  --weight_decay 0 --threshold_lr_mult 1.0 --label_smooth 0.1 \
  --train_l1_threshold 0 --train_l2_threshold 0 \
  --seed "$SEED" --print_freq 100 --save "$S" --epochs "$EP" "${CK[@]}" "${CONT[@]}"
rc=$?
[ $rc -eq 0 ] && [ "$(tail -n 1 "$S/training_history.csv" | cut -d, -f1)" = "$EP" ] && touch "$S/DONE"
echo "[$(date '+%F %T')] END $P/$NAME (exit $rc)"
