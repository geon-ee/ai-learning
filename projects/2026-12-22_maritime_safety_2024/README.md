# [2026-12-22 실습] 2024 항만·해협 통합 해양안전 AI & 물류 관제 대시보드 (v2)

기존 2024년 일별 해수면 온도(`C:\ocean-ai\work\data\2026-12-21_sst_2024\sst.day.mean.2024.nc`, 읽기 전용 보존)에
**NOAA PSL 2024 전구 기상·해빙 재분석(6종)**과 **Open-Meteo Marine 18개 주요 항만·초크포인트 실제 파고**를 결합해
**물리 기반 해양안전 위험지수**, **RTX 5060 PyTorch AI 예측·불확실성 모델(v2)**, **A* 위험 회피 우회 항로·선종 프리셋 대시보드**, **원자료 수식 검산 및 실제 사례 대조**까지 통합 구축했습니다.

---

## 1. 주요 결과물 (`C:\ocean-ai\work\projects\2026-12-22_maritime_safety_2024\`)
- **[maritime_safety_2024_dashboard.html](maritime_safety_2024_dashboard.html)**: 서버 없이 브라우저에서 바로 열리는 오프라인 인터랙티브 대시보드 v2
  - **모던 해양 관제 UI + 1px 해안선 윤곽선 강조**: 전 지구 Global(태평양/대서양 중심 + 8개 초크포인트 프리셋) ↔ **한반도·동북아 0.25° 고해상도** 즉시 전환
  - **🧭 실시간 A* 위험 회피 우회 항로 탐색**: 18개 항만 중 출발·도착항 선택 시 **최단 해상 항로(점선)** vs **A* 안전 우회 항로(에메랄드 실선)**를 동시 시각화하고 `"거리 +X% 증가, 최대 위험 -Y% 감소"` 트레이드오프 및 구간별 위험 프로파일 비교
  - **🚢 선종별 리스크 프리셋 토글**: `소형 어선(≥45)` / `연안 여객선(≥50)` / `표준 종합(≥55)` / `대형 컨테이너선(≥60)` 전환 시 지도·항만 경보·A* 우회 항로가 실시간 재계산
  - **📍 18개 주요 항만·초크포인트 & 80% 신뢰구간 예측**: 클릭 시 366일 실제 유의파고 + **Quantile Port-GRU 익일 예측(P10~P90 80% 불확실성 밴드)** 그래프 표시
  - **하단 4-Tab 분석 덱**:
    1. `🤖 AI v2 검증 & 오차 진단`: v1 vs v2 비교표 + 한반도 0.25° Q4 오차 TOP 5 물리적 원인 진단(클릭 시 AI 오차지도 이동)
    2. `⚠️ 2024 실제 사례 대조 & TOP 10`: 2024년 실제 기상청 풍랑·해무특보·여객선 통제 4건 대조 카드 + TOP 10 이벤트
    3. `🔬 원자료 검산 & 선종 민감도`: NetCDF·JSON 원자료 직접 수식 검산(3/3 PASS) + **2일차 원자료 교차검산(NSIDC G02202 V6 북극 해빙 · 부산 5년 OISST)** + 선종·임계값 민감도 + 적용 범위/한계
    4. `📊 2024년 연간·월별 추이`: 366일 위험 추이 및 월별 요인 분해
- **제출·발표용 리포트 & 평가 차트**
  - [VERIFICATION_AND_SCOPE.md](VERIFICATION_AND_SCOPE.md): 원자료 수식 검산, 선종·임계값 민감도, 실제 사례 대조, **2일차 NSIDC 북극 해빙·부산 5년 교차검산**, 적용 범위 요약
  - [DATA_SOURCES.md](DATA_SOURCES.md): 모든 원본·수업용 파일 이름, 제품 버전, 출처 URL 및 받은 날짜 기록
  - [day02_cross_validation.png](day02_cross_validation.png), [ai_evaluation_summary.png](ai_evaluation_summary.png), [ports_forecast_examples.png](ports_forecast_examples.png) (80% 신뢰구간 밴드 포함)
  - [ai_model_results.json](ai_model_results.json), [verification_report.json](verification_report.json), [ports_summary_2024.csv](ports_summary_2024.csv)

---

## 2. AI 예측 모델 v2 실측 성능 (RTX 5060, PyTorch 2.11+cu128)
- **엄격 시계열 분할**: 1~9월 학습 / **10~12월(Q4) 테스트** (미래 데이터 누수 차단)
- **v2 물리 피처 추가**: 기존 8채널 + **전일 대비 기압변화(`ΔSLP`) + 수온변화(`ΔSST`) + 해안선 거리 마스크(`dist_to_coast`)**

| 모델 / 대상 | 선행 | v2 RMSE | 지속성 RMSE | 개선율 | v1 RMSE | R | F1 / 80% 신뢰구간 포함률 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **한반도 0.25° U-Net v2** (종합) | t+1일 | **8.66** | 9.89 | **+12.4%** | 8.84 | 0.660 | F1 0.269 |
| **한반도 0.25° U-Net v2** (종합) | t+3일 | **10.80** | 12.02 | **+10.2%** | 11.02 | 0.440 | F1 0.205 |
| **전 지구 1.0° Circular U-Net v2** (종합) | t+1일 | **6.18** | 9.15 | **+32.5%** | 6.21 | 0.958 | F1 0.946 |
| **전 지구 1.0° Circular U-Net v2** (종합) | t+3일 | **9.30** | 11.59 | **+19.7%** | 9.39 | 0.901 | F1 0.931 |
| **18개 항만 Quantile GRU** (실제 파고 m) | t+1일 | **0.555 m** | 0.580 m | **+4.3%** | 0.538 m | 0.812 | **80%구간 포함 76.5%** (폭 1.04m) |
| **18개 항만 Quantile GRU** (실제 파고 m) | t+3일 | **0.781 m** | 0.868 m | **+10.0%** | 0.801 m | 0.633 | **80%구간 포함 76.0%** (폭 1.59m) |

*(참고: Port-GRU v2는 8월 중순~9월 말 45일을 Split-Conformal 보정 구간으로 분리해 Q4 80% 신뢰구간 포함률 ~76%를 확보했습니다. 인천항 Q4 파고는 RMSE 0.39m, 포함률 81.5%.)*

---

## 3. 재실행 파이프라인
```powershell
C:\ocean-ai\.venv\Scripts\python.exe C:\ocean-ai\work\projects\2026-12-22_maritime_safety_2024\download_data.py
C:\Users\User\AppData\Local\Python\bin\python.exe C:\ocean-ai\work\projects\2026-12-22_maritime_safety_2024\prepare_dataset.py
C:\ocean-ai\.venv\Scripts\python.exe C:\ocean-ai\work\projects\2026-12-22_maritime_safety_2024\train_models.py
C:\Users\User\AppData\Local\Python\bin\python.exe C:\ocean-ai\work\projects\2026-12-22_maritime_safety_2024\verify_and_sensitivity.py
C:\ocean-ai\.venv\Scripts\python.exe C:\ocean-ai\work\projects\2026-12-22_maritime_safety_2024\build_dashboard.py
```
