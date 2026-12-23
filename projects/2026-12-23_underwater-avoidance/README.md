# 2.5D Underwater Obstacle Avoidance & Virtual Steering Simulator

SUIM 수중 시맨틱 세그멘테이션(**SegFormer-B2**)과 단안 깊이 추정(**Depth Anything V2 Small**)을 결합하여 픽셀별 2.5D 위험도 $R(x, y) = W(\text{class}) \cdot C(x, y)^\gamma$ 를 산출하고, 3×3 섹터 기반 가상 조향(Surge / Yaw / Heave)과 실시간 웹 대시보드를 제공하는 프로젝트입니다.

---

## 1. 폴더 구조

```text
~/work/underwater-avoidance/
├── .gitignore                 # data/, *.zip, checkpoints/, outputs/, .venv/, .cache/ 제외
├── README.md
├── requirements.txt
├── scripts/
│   └── start_server.sh        # FastAPI 대시보드 백그라운드 기동 스크립트
├── src/
│   ├── suim_dataset.py        # SUIM 8-class RGB(>127) 매핑, train/val/test 분할, 클래스 가중치
│   ├── extract_suim.py        # suim_avoidance.zip 무결성 추출 및 업로드 zip 자동 정리
│   ├── train_segformer.py     # Branch A: SegFormer-B2 학습 (Weighted CE + Soft Dice + Early Stopping)
│   ├── depth_model.py         # Branch B: Depth Anything V2 Small 정규화 근접도 C(x,y) ∈ [0,1]
│   ├── controller.py          # 2.5D 위험도 융합, 모폴로지 디노이즈, 3×3 P95 섹터 제어, EMA 필터
│   ├── visualizer.py          # 저채도 엔지니어링 팔레트, CIVIDIS 깊이 맵, 커스텀 위험 LUT, HUD
│   ├── inference.py           # 듀얼 모델 통합 추론 엔진
│   ├── evaluate.py            # SUIM TEST 정량 평가, 2D vs 2.5D 비교, FP32/FP16 벤치마크, 샘플 생성
│   ├── app.py                 # FastAPI 백엔드 (/api/health, /api/metrics, /api/samples, /api/infer)
│   └── verify_api.py          # 엔드포인트 통합 자체 검증 스크립트
├── tests/
│   ├── test_masks.py          # RGB/BGR 채널 순서 및 >127 이진화·8클래스 분포 검증 테스트
│   └── test_controller.py     # 2.5D 원거리 감쇠, 다이버 양보, Marine Snow 제거, EMA 안정화 테스트
├── web/
│   ├── index.html             # 미니멀 엔지니어링 웹 대시보드
│   ├── styles.css             # 저채도 슬레이트/틸/앰버/테라코타 UI 스타일
│   └── app.js                 # 실시간 슬라이더 재계산, 2x2/탭 전환, 이미지/MP4 업로드, EMA 차트
├── checkpoints/               # Git 제외 (segformer_b2_best.pt)
├── data/                      # Git 제외 (suim_avoidance/)
└── outputs/                   # Git 제외 (metrics.json, train_history.json, samples/)
```

---

## 2. 최종 성능 요약 (SUIM TEST 110장, NVIDIA RTX 6000 Ada)

### Branch A — SegFormer-B2 세그멘테이션 (`512×512`)
- **Test mIoU:** `71.81%` (`0.7181`) / **Pixel Accuracy:** `88.63%`
- **학습 설정:** `nvidia/segformer-b2-finetuned-ade-512-512`, Class-weighted CE (0.6) + Soft Dice (0.4), AdamW + Cosine LR, Early Stopping (Epoch 9 Best Val mIoU `65.77%`)

| Code | Class | Risk Weight ($W$) | Test IoU |
|---|---|---:|---:|
| `BW` | Background Waterbody | 0.0 | **91.24%** |
| `HD` | Human Divers | 1.0 | **85.99%** |
| `FV` | Fish / Vertebrates | 0.3 | **80.55%** |
| `WR` | Wrecks / Ruins | 0.8 | **78.93%** |
| `RO` | Robots / Instruments | 1.0 | **75.87%** |
| `RI` | Reefs / Invertebrates | 0.8 | **74.93%** |
| `SR` | Sand / Sea-floor | 0.8 | **69.71%** |
| `PF` | Plants / Sea-grass | 0.3 | **17.25%** |

### Branch B & 2D vs. 2.5D 회피 비교 ($\gamma=2.0$, $\text{STOP}=0.55$)
- **Depth Anything V2 극성 검증:** 전경 객체 평균 근접도 `0.6257` vs 배경 수역 `0.0656` (`polarity_verified = true`)
- **원거리 장애물(48장) 불필요 정지(False STOP):** 2D `48건` → 2.5D `6건` (**-87.5% 감소**)
- **원거리 장애물 불필요 경고(False Alert):** 2D `48건` → 2.5D `32건` (**-33.3% 감소**)
- **전체 테스트셋 STOP/YIELD 빈도:** 2D `89건` → 2.5D `36건` (**-59.6% 감소**, 정상 `CRUISE` `0건 → 18건`)
- **연속 프레임 EMA 필터($\alpha=0.35$):** Yaw 지터 **-66.1% 감소**

### 듀얼 모델 추론 벤치마크 (SegFormer-B2 + Depth Anything V2 + 2.5D Controller, `512×512`)

| Precision | Seg (ms) | Depth (ms) | Controller (ms) | Mean Latency (ms) | P95 Latency (ms) | Throughput (FPS) |
|---|---:|---:|---:|---:|---:|---:|
| **FP32** | 27.36 | 24.85 | 4.53 | 56.85 | 95.86 | **17.59 FPS** |
| **FP16 (AMP)** | 30.58 | 21.68 | 4.86 | 57.25 | **81.38** | **17.47 FPS** |

*(참고: 공용 GPU 환경의 부하 변동에 따라 초기 단독 측정 시 FP32 11.69 FPS / FP16 18.28 FPS (1.56x)까지 관측되었으며, 위 표는 최신 재평가 기준 실측치입니다.)*

---

## 3. 실행 방법 (원격 GPU 서버)

```bash
cd ~/work/underwater-avoidance
export HF_HOME=~/work/underwater-avoidance/.cache/huggingface

# 1) 마스크 및 컨트롤러 단위 테스트
.venv/bin/python -m pytest -v tests/

# 2) SegFormer-B2 재학습 (선택)
.venv/bin/python -m src.train_segformer --epochs 24 --patience 6 --batch-size 8

# 3) 정량 평가 및 샘플 시각화 생성
.venv/bin/python -m src.evaluate

# 4) FastAPI 웹 대시보드 기동 (0.0.0.0:8000)
bash scripts/start_server.sh

# 5) API 엔드포인트 자체 검증
.venv/bin/python src/verify_api.py http://127.0.0.1:8000
```

---

## 4. Windows 브라우저에서 대시보드 접속하기 (SSH 포트포워딩)

로컬 Windows PowerShell에서 아래 명령어를 실행한 뒤 브라우저로 접속하세요:

```powershell
# ~/.ssh/config 에 GPU_server (10.174.96.119:28881, geon)가 등록되어 있는 경우
ssh -N -L 8000:127.0.0.1:8000 GPU_server

# 또는 호스트/포트를 직접 지정하는 경우
ssh -N -p 28881 -L 8000:127.0.0.1:8000 geon@10.174.96.119
```

브라우저 주소창:
- **대시보드 URL:** `http://localhost:8000`
