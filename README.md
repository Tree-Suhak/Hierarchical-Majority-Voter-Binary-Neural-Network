# HMV: Hierarchical Majority Voting for Binary Neural Networks with Real-Valued Shortcuts

이진 신경망(BNN)의 이진 합성곱에서 **popcount → 다비트 누산 → 출력당 FP 연산(×α, BN)** 경로를
**계층적 다수결(Hierarchical Majority Voting, HMV)** 로 바꾸는 연구 코드입니다.
실수 shortcut이 있는 ReActNet-18에서 BN과 skip connection을 그대로 유지한 채 학습합니다.

## 1. 무엇을 하려는가

기존 BNN의 출력 1개는 XNOR 결과를 64비트씩 popcount하고, ⌈N/64⌉클럭 동안 다비트로 누산한 뒤
정수 → FP 변환, ×α, BN을 거쳐 실수 shortcut에 더해집니다 (N = C_in·3·3).

HMV는 이 경로를 다음처럼 바꿉니다.

```
XNOR (64비트/클럭)
  → 지역 투표: G비트마다 일치 수 ≥ T1 이면 1          (T1 = G/2 + 1, 고정)
  → [3-level만] 청크 투표: 한 클럭의 64/G 표 중 ≥ T2   (T2 = (64/G)/2 + 1, 고정)
  → 투표 카운터: 클럭마다 표를 셈
  → 최종 비교: 카운트 ≥ T_final 이면 1                (T_final = ⌊n/2⌋ + 1, n = 유효 표 수)
  → 1비트로 미리 계산한 두 값 BN(+α), BN(−α) 중 하나를 선택 (MUX)
  → + 실수 shortcut → RPReLU → 다음 블록
```

- 다비트 누산기 대신 작은 투표 카운터, 출력당 FP 연산 대신 MUX 하나가 남습니다.
- BN은 MUX로 고르는 두 값 안에 정확히 들어가므로, 실수 shortcut이 있는 구조에서도 BN을 유지합니다.
- 설정 이름: `2L-G64` = 2-level, 지역 그룹 64비트 / `3L-G8` = 3-level, 지역 그룹 8비트 (8 × 8 → 청크 → 카운터).
- 학습은 forward에서 실제 정수 투표를 그대로 쓰고, backward는 STE(Bi-Real 다항식 근사)로 계산합니다.

## 2. 학습 단계

ReActNet의 2단계 학습(Step-1: 활성값 이진화, Step-2: 가중치 이진화)을 따르고, HMV를 넣는 시점에 따라 두 경로가 있습니다.

| 경로 | 흐름 | 설명 |
|---|---|---|
| **Exact** (기준) | Step-1 → Step-2 | 공식 ReActNet. conv 출력은 popcount 다비트 그대로 |
| **A안** | Step-1 → Step-2 (Exact) → **Step-3: HMV** | 학습된 Exact 모델의 popcount를 HMV로 바꿔 재학습 |
| **B안** | Step-1 → **Step-2: 이진 가중치 + HMV** | Exact Step-2 없이 Step-1에서 바로 HMV와 함께 학습 |

공통 설정: Adam lr 1e-3, weight decay 0, KD(teacher: CIFAR-10 ResNet-18 / ImageNet ResNet-34), T1·T2 고정(다수결), channel 배선.

## 3. 디렉토리

```
cifar10/
  utils/                      KD loss 등 (공식 ReActNet utils/)
  resnet/
    cifar10_train_utils.py    Step-1·Exact Step-2 공용 학습 유틸 (※ 서버에서 추가 필요, 아래 참고)
    1_step1/                  Step-1: 활성 이진(RSign), 가중치 실수
      birealnet.py  train_cifar10.py  run_cifar10.sh
    2_step2_exact/            Exact Step-2: 가중치 α·sign(w), popcount 다비트 출력
      birealnet_exact.py  train_cifar10_exact.py  run_exact_step2.sh
    3_step3/                  HMV 모델과 학습 (A안·B안 공통)
      birealnet_hmv.py  train_hmv.py  experiment_utils.py  run_ab.sh
imagenet/                     공식 ReActNet-18 (7×7 stem) 위에 같은 HMV 연산자
  birealnet_hmv.py  imagenet_hmv.py  train_imagenet_hmv.py  eval_imagenet_hmv.py  run_imagenet.sh
```

## 4. 준비

- PyTorch 2.x + torchvision (NVIDIA NGC PyTorch 컨테이너에서 사용), numpy
- CIFAR-10 teacher: [huyvnphan/PyTorch_CIFAR10](https://github.com/huyvnphan/PyTorch_CIFAR10)의 `cifar10_models/` 와 `state_dicts/resnet18.pt`
- ImageNet: [liuzechun/ReActNet](https://github.com/liuzechun/ReActNet) (Step-1·Step-2 학습, `utils/`의 KD loss)
- 데이터: CIFAR-10 (`cifar-10-batches-py`), ImageNet (`train/`, `val/` ImageFolder 구조)

경로는 환경변수로 바꿀 수 있습니다 (기본값은 서버 컨테이너 기준).

| 변수 | 기본값 | 쓰는 곳 |
|---|---|---|
| `DATA_ROOT` | `/workspace/datasets/cifar10` | CIFAR-10 |
| `TEACHER_REPO` | `/workspace/PyTorch_CIFAR10` | CIFAR-10 |
| `STEP1_CKPT`, `EXACT_CKPT` | 각 단계 폴더의 `model_best.pth.tar` | CIFAR-10 HMV |
| `DATA`, `OFFICIAL` | `/datasets/imagenet`, `/workspace/code/ReActNet_official` | ImageNet |

## 5. 실행 방법

### CIFAR-10

```bash
cd cifar10/resnet

# Step-1 (256 epoch, batch 128, wd 1e-5)
cd 1_step1 && TEACHER_CHECKPOINT=$TEACHER_REPO/cifar10_models/state_dicts/resnet18.pt bash run_cifar10.sh && cd ..

# Exact Step-2 (256 epoch, batch 128, wd 0) — Exact 기준선이자 A안의 출발점
cd 2_step2_exact && GPU=0 bash run_exact_step2.sh && cd ..

# HMV: GPU=<번호|UUID> bash run_ab.sh <A|B> <이름> <G> <L> <seed> [epoch=64]
cd 3_step3
GPU=0 bash run_ab.sh A 2L_G64 64 2 1     # A안, 2-level G64
GPU=0 bash run_ab.sh A 2L_G8   8 2 1     # A안, 2-level G8
GPU=0 bash run_ab.sh B 3L_G8   8 3 1     # B안, 3-level G8 (8 × 8)
GPU=1 bash run_ab.sh A 2L_G4   4 2 1     # 작은 fan-in 비교
```

백그라운드 실행 예:

```bash
mkdir -p logs
GPU=0 nohup bash run_ab.sh B 3L_G8 8 3 1 > logs/v8_B_3L_G8.log 2>&1 &
tail -n 3 logs/v8_B_3L_G8.log
tail -n 1 models_v8_B_3L_G8/training_history.csv
```

- 결과 폴더: `3_step3/models_v8_<경로>_<이름>/` (`training_history.csv`, `checkpoint.pth.tar`, `model_best.pth.tar`, 끝나면 `DONE`)
- `training_history.csv` 열: epoch, learning_rate, train_loss, train_ce_loss, train_kd_loss, train_acc1, train_acc5, val_loss, val_acc1, val_acc5, best_acc1, elapsed_sec
- 중간에 멈추면 같은 명령을 다시 실행하면 이어서 학습합니다.
- G ≤ 16에서는 메모리를 아끼려고 `--hmv_checkpoint`가 자동으로 켜집니다 (결과는 같고 속도만 느려짐).

### ImageNet (GPU 2장)

Step-1과 Exact Step-2는 공식 ReActNet 저장소의 `resnet/1_step1`, `resnet/2_step2` 스크립트로 학습합니다.

```bash
cd imagenet
MODE=A      INIT=<Exact Step-2 model_best.pth.tar> bash run_imagenet.sh   # A안 8 epoch
MODE=A_PLUS INIT=results/A_2L-G64_ep8_wd0/model_best.pth.tar bash run_imagenet.sh   # +8 epoch, LR 절반
MODE=B      INIT=<Step-1 model_best.pth.tar> bash run_imagenet.sh         # B안 8 epoch
MODE=EVAL   INIT=results/A_2L-G64_ep8_wd0/model_best.pth.tar bash run_imagenet.sh  # 결정적 FP32 평가
```

- 학습 중 출력되는 정확도는 TF32·cuDNN 비결정성 때문에 조금 다를 수 있으므로, 보고값은 `MODE=EVAL`(결정적 FP32) 결과를 씁니다.
- `CONFIG=3L-G8` 처럼 다른 설정을 줄 수 있습니다.

## 6. 현재 결과 (2026-12-21 기준, seed 1)

CIFAR-10, ReActNet-18, last top-1 (괄호: best)

| 설정 | 경로 | wd | HMV 학습 | top-1 (%) |
|---|---|---|---|---|
| Exact (기준) | — | 0 | — | 93.56 (93.86) |
| 2L G64 | A안 | 1e-5 | 64 ep | 88.99 |
| 2L G64 | A안 | 0 | 64 ep | 91.73 (91.86) |
| 2L G16 | A안 | 0 | 64 ep | 91.93 (92.06) |
| 2L G8 | A안 | 0 | 64 ep | 91.75 (92.05) |
| 3L G16 | A안 | 0 | 64 ep | 91.39 (91.39) |
| 2L G64 | B안 | 0 | 64 ep | 91.67 |
| 2L G64 | B안 | 0 | 256 ep | 92.55 (92.85) |

ImageNet, ReActNet-18, 2L G64, wd 0 (결정적 FP32 평가)

| 설정 | top-1 / top-5 (%) |
|---|---|
| Exact (기준) | 65.29 / 85.89 |
| A안 8 epoch | 54.76 / 77.96 |
| A안 +8 epoch | 55.54 / 78.82 |
| B안 8 epoch | 54.36 / 77.61 |

진행 중: CIFAR-10 B안 2L G8 · B안 3L G8 · A안 2L G4, A안 3L G8 최종값 확인.
