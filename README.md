# ADLip

얼굴 전체 대신 **96×96 입술 영역**만 음성에 맞춰 생성하는 연구용 모델입니다. 기준 입술의 latent에 음성으로 예측한 변화량을 더해 입술 영상을 만듭니다.

- 기간: 2026.01 ~ 2026.06, 가톨릭대학교 컴퓨터 비전 연구실 · 캡스톤디자인
- 역할: 팀장. 생성기와 학습 과정 설계·구현
- 수상: 2026-1학기 캡스톤디자인 경진대회 장려상

## 구조

```text
기준 입술 16프레임 → VAE encoder → latent ─┐
                                          ├→ 음성 cross-attention ×2 → 시간 self-attention ×2
음성 → Whisper-tiny feature (384차원) ─────┘                          ↓
                          생성 입술 ← VAE decoder ← latent + alpha × 변화량
```

- VAE는 학습하지 않습니다. 생성기 파라미터는 13,158,404개입니다.
- 얼굴 전체가 아닌 입술만 생성하는 이유는 음성이 가장 직접적으로 결정하는 부분이 입술이라고 판단했기 때문입니다.

## 결과

| 설정 | LSE-C ↑ | LSE-D ↓ |
|---|---:|---:|
| 동기화 손실 없음 | 0.083 | 14.983 |
| LatentSync | 5.472 | 9.071 |
| SyncLT | 1.898 | 12.146 |
| LatentSync + SyncLT | **5.966** | **8.583** |

연구 당시 기록한 수치이며, 이 저장소를 정리한 뒤 다시 측정한 값이 아닙니다. **SyncLT는 공동 연구자가 개발했고 이 저장소에 코드가 없습니다.** 따라서 SyncLT가 포함된 두 결과는 이 저장소만으로 재현할 수 없습니다.

## 설치

Python 3.10 이상과 ffmpeg가 필요합니다.

```bash
pip install -r requirements.txt
```

동기화 손실을 쓰려면 [LatentSync](https://github.com/bytedance/LatentSync)의 SyncNet 가중치를 `checkpoints/latentsync_syncnet.pt`에 저장합니다. 데이터와 가중치는 저장소에 포함하지 않습니다.

## 데이터 준비

[HDTF](https://github.com/MRzzm/HDTF) 영상을 입술 생성 학습에 맞게 직접 전처리해 사용했습니다. HDTF는 YouTube 영상 주소와 구간 정보를 제공하는 고해상도 발화 영상 데이터셋이며 CC BY 4.0으로 공개되어 있습니다. 이 저장소에는 영상과 전처리 결과를 포함하지 않습니다.

### 전처리 과정

| 순서 | 처리 | 결과 |
|---|---|---|
| 1 | 16 kHz 단일 채널 음성 추출 | `audio.wav` |
| 2 | MediaPipe FaceMesh로 두 눈이 수평이 되도록 회전하고, 입술 landmark 20개에 여백 10픽셀을 더해 자른 뒤 96×96으로 변경 | `frames/*.png` |
| 3 | Whisper-tiny feature(초당 50개)를 영상(초당 25프레임)에 맞춰 선택하고, 얼굴이 검출된 프레임만 저장 | `audio_feature.npy` [N, 384], `frame_indices.npy` |
| 4 | SyncNet 입력용 256×256 얼굴과 입술 좌표 저장 | `face_frames/*.png`, `lip_meta.npy` [N, 6] |
| 5 | SyncNet 입력용 80차원 mel 계산 | `mel_latentsync.npy` [80, T] |

HDTF 안내에 따라 구간별로 나눈 25 fps 영상을 `data/HDTF/videos/*.mp4`에 저장하고 순서대로 실행합니다. 코드가 25 fps를 가정하므로 다른 fps의 영상은 먼저 변환해야 합니다.

```bash
python data/preprocess.py                  # 1~3
python data/extract_face_and_lip_meta.py   # 4
python data/precompute_mel_latentsync.py   # 5
```

`extract_face_and_lip_meta.py`의 기본값 `--rotation original`은 연구 당시 코드와 같습니다. 이 코드는 얼굴을 수평으로 맞출 때 반대 방향으로 회전합니다. 새로 학습할 때는 `--rotation corrected`를 쓸 수 있지만, 이 설정으로 학습한 결과는 없습니다.

### 데이터 분할

영상 구간 399개를 학습 318개, 검증 39개, 테스트 42개로 나눴습니다. 목록은 `data/splits/`에 있습니다. 150프레임 미만이거나 얼굴이 연속으로 검출된 구간이 부족한 영상은 학습할 때 제외됩니다.

파일 이름을 기준으로 보면 같은 원본 영상의 다른 구간이 학습과 검증에 11개, 학습과 테스트에 6개 겹칩니다. 따라서 **처음 보는 인물에 대한 성능을 측정하는 분할이 아닙니다.**

## 학습

| 단계 | 추가하는 손실 | 설정 |
|---|---|---|
| 1 | latent 복원, 기준 입술 일관성, 무음, 변화량 제한 | `configs/train_stage1.yaml` |
| 2 | LatentSync 기반 동기화 손실 | `configs/train_stage2.yaml` |
| 3 | 입술 판별기(GAN) | `configs/train_stage3.yaml` |

```bash
python train.py --cfg configs/train_stage1.yaml
python train.py --cfg configs/train_stage2.yaml --ckpt results/<stage1>/best.pt
python train.py --cfg configs/train_stage3.yaml --ckpt results/<stage2>/best.pt
```

- `--ckpt`를 쓰면 저장된 epoch 다음부터 시작하고, `train.epochs`는 **마지막 epoch 번호**입니다. 3단계 설정은 `epochs: 10`이므로 저장된 epoch가 10 이상이면 학습하지 않습니다. 이어갈 epoch에 맞게 값을 늘려야 합니다.
- `best.pt`는 기본적으로 **학습 손실**을 기준으로 저장합니다. 검증 latent 손실을 기준으로 하려면 `--best_metric val_latent`를 추가합니다.
- 학습 중 샘플을 저장하려면 `utils/visualizer.py`의 `SAMPLES`에 있는 HDTF 영상 3개가 필요합니다.
- 나머지 실험 설정은 `configs/experiments/`에 있습니다.

## 추론

```bash
python scripts/inference.py \
  --ref_dir data/HDTF/processed/<기준 영상> \
  --audio_dir data/HDTF/processed/<음성 영상> \
  --cfg configs/train_stage2.yaml --ckpt results/<실험>/best.pt
```

전처리하지 않은 영상은 `scripts/inference_raw_video.py`를 사용합니다. 입술을 자르는 방식이 학습 전처리와 다르므로 결과가 달라질 수 있습니다.

## 테스트

```bash
pip install pytest && pytest -q
```

임의 데이터로 생성기 출력 크기, 파라미터 수, 학습 1회, 설정 파일을 CPU에서 확인합니다. 학습 성능은 확인하지 않습니다.

## 한계

- 결과표의 각 행에 쓴 설정 파일과 가중치를 확인할 수 있는 기록이 남아 있지 않습니다.
- LSE-C/D 평가 코드는 포함하지 않았습니다.
- 검증의 SyncNet feature 손실은 과거에 예측끼리 비교하는 오류가 있어 정답과 비교하도록 고쳤습니다. 과거 로그의 `val/loss_sync_fm`은 사용할 수 없습니다.

## 출처

- 데이터: Zhang et al., [Flow-Guided One-Shot Talking Face Generation With a High-Resolution Audio-Visual Dataset](https://github.com/MRzzm/HDTF), CVPR 2021
- `models/latentsync.py`는 [LatentSync](https://github.com/bytedance/LatentSync)(Apache-2.0) 코드를 수정한 것입니다.
