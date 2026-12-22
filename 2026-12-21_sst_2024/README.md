# [2026-12-21 실습] 2024년 해수면 온도(SST) 분석 및 인터랙티브 시각화

원본 데이터(`data/2026-12-21_sst_2024/sst.day.mean.2024.nc`, 약 449 MB)는 저장소에서 제외했습니다.
모든 스크립트는 원본 파일을 읽기 전용으로만 열며 수정하지 않습니다.

## 주요 웹 페이지 (오프라인 단일 HTML)
- `sst_2024_global_interactive.html` (6.31 MB): 전 세계 1.0°(180×360×366일) 대화면 탐색기
  - 태평양/대서양 중심 전환, 해역 확대 프리셋(한반도·북태평양·북대서양·인도양·적도·남극해)
  - 날짜 선택/재생, 두 날짜 비교(B−A), 기준 온도 슬라이더, 전 지구 ≥기준온도 비율(%) 그래프
- `sst_2024_interactive.html` (2.85 MB): 한반도 주변 0.25° 고해상도 탐색기
- `sst_2024_report.html`: 전체 시각화, 이상 수치·극값 요약, TOP 10 급변 표, RTX 5060 벤치마크 리포트

## 이미지 · 애니메이션
- `sst_2024_korea_daily.webp`: 366일 전체 일별 SST 타임랩스 (Animated WebP)
- `sst_2024_korea_monthly.gif`: 월평균 SST 변화 GIF (1~12월)
- `sst_2024_sea_comparison.png`: 동해·서해·남해 대표 지점 일별/월평균 비교
- `sst_2024_hot_days.png`: 고수온 일수(≥28°C) 공간 분포
- `sst_2024_annual_range.png`: 연교차(최고−최저) 공간 분포
- `sst_2024_daily_change.png`: 일일 변동폭(ΔSST) 및 급변 이벤트
- `sst_2024_busan_daily.png`: 부산 남쪽(`34.625°N, 129.125°E`) 366일 수온(25°C, 28°C 기준선)
- `sst_2024_feb_vs_aug.png`: 2월 vs 8월 한반도 수온 히트맵 비교
- `sst_2024_box_comparison.png`: 권역별 박스 평균 및 자체 기준 간이 열파(P90 5일↑ 연속)
- `sst_2024_sep21_drop_map.png`: 2024-09-20 → 09-21 동·서해 동시 급락 공간 분포
- `sst_2024_global_gpu_bench.png`: 전 지구 3.8억 칸 CPU vs RTX 5060 GPU 벤치마크

## 경량 데이터 (CSV / JSON)
- `busan_sst_2024_daily.csv`: 부산 남쪽 단일 지점 일별 수온
- `busan_grid12x12_2024.csv`: 부산 주변 12×12 격자 × 366일 (52,704행)
- `sst_2024_global_hot28_daily.csv`: 전 지구 일별 ≥28°C 바다 칸 수·비율(%)
- `sst_2024_global_gpu_bench.json`: RTX 5060 실측 속도 요약
- `sst_2024_deep_analysis.json`: 권역 박스 평균, 간이 열파, 일일 급변 TOP 10

## 실행 스크립트 (Python)
- `make_sst_gif.py`, `make_sst_report.py`, `make_sst_interactive.py`, `make_sst_global_interactive.py`, `make_busan_and_feb_aug.py`, `make_deep_analysis.py`, `gpu_global_benchmark.py`, `plot_gpu_benchmark.py`

## 핵심 실측 결과 요약
- **전 지구 379,468,800칸(1.41 GB float32) GPU 벤치마크 (RTX 5060, PyTorch 2.11+cu128)**:
  - CPU: `1,964.2 ms` / GPU 순수 연산: `297.5 ms` (**6.6×**) / 전송+연산: `490.2 ms` (**4.0×**)
  - 전 지구 `≥28°C` 최고 비율: **19.25%** (`2024-04-25`, 바다 칸 기준 / 육지 포함 시 12.83%)
- **2024-09-20 → 09-21 급락 이벤트**: 박스 평균 기준 일일 급변 1·2위 (`서해 -1.07°C`, `동해 -0.93°C`, 최대 격자 급락 `-2.14°C` at `40.62°N, 131.62°E`)
