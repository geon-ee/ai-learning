# 데이터 출처 및 수신 기록 (Data Sources & Provenance)

수업 자료실 안내("파일 이름과 출처, 받은 날짜를 적어 두세요")에 따라 본 프로젝트에서 사용하는 모든 원본·수업용 파일의 출처와 보관 경로를 정리했습니다.
모든 원본 파일은 읽기 전용으로만 열며 수정하지 않습니다.

| 구분 | 파일명 / 폴더 | 출처 · 제품 버전 | 받은 날짜 | 보관 위치 (작업 폴더 기준) | 용도 |
|---|---|---|---|---|---|
| 1일차·2일차 원본 | `sst.day.mean.2024.nc` (449 MB) | NOAA OISST v2.1 (NOAA PSL 연간 자료, `https://psl.noaa.gov/data/gridded/data.noaa.oisst.v2.highres.html`) | 2026-12-21 | `data/2026-12-21_sst_2024/` | 2024 전 지구 0.25° 일별 해수면 온도(SST) |
| 2일차 원본 | `icec.day.mean.2024.nc` (62 MB) | NOAA OISST v2.1 Ice (NOAA PSL, `https://downloads.psl.noaa.gov/Datasets/noaa.oisst.v2.highres/`) | 2026-12-22 | `data/2026-12-22_maritime_safety_2024/` | 2024 전 지구 0.25° 일별 해빙 농도 |
| 2일차 원본 | `air.sig995.2024.nc`, `rhum.sig995.2024.nc`, `uwnd.10m.gauss.2024.nc`, `vwnd.10m.gauss.2024.nc`, `slp.2024.nc` | NOAA PSL NCEP/NCAR Reanalysis 1 (`https://downloads.psl.noaa.gov/Datasets/ncep.reanalysis.dailyavgs/`) | 2026-12-22 | `data/2026-12-22_maritime_safety_2024/` | 2024 일별 해상 기온·습도·10m 바람·해면기압 |
| 2일차 원본 | `ports_marine_2024.json` (472 KB) | Open-Meteo Marine Archive API (`https://marine-api.open-meteo.com/v1/marine`) | 2026-12-22 | `data/2026-12-22_maritime_safety_2024/` | 18개 항만·초크포인트 2024 일별 유의파고·너울·파주기 |
| 2일차 원본 (교차검산) | `sic_psn25_20230315_F17_v06r00.nc`, `sic_psn25_20230615_F17_v06r00.nc`, `sic_psn25_20230915_F17_v06r00.nc`, `sic_psn25_20240331_F17_v06r00.nc`, `sic_psn25_20240724_F17_v06r00.nc` | NOAA/NSIDC G02202 Version 6 (북반구 25 km 극투영 일별 해빙 농도, Meier 외, `https://nsidc.org/data/g02202/versions/6`) | 2026-12-22 | `data/2026-12-22_maritime_safety_2024/nsidc_g02202/` | 2일차 계절 변화(`215, 217`), `0%` vs `빈칸(255)` QA 필터(`surface_type==50`, `(qa_flag & 8)==0`), OISST 해빙 교차검산 |
| 2일차 수업 파일 | `busan_2020_2024.nc`, `busan_sst_grids.csv`, `seaice_cells.csv` | 수업 데이터 자료실 (`https://lecture.expandsource.com/ocean-ai-2026/data`) | 2026-12-22 | `labs/day02/` | 부산 앞바다 5년(2020~2024) 장기 수온 맥락, 시간 vs 공간 변화 검산, 북극 해빙 4칸 대조 |

## 인용 및 주의사항
- **NOAA OISST v2.1**: NOAA NCEI / NOAA PSL (사용 기간: 2020~2024 부산 해역, 2024 전 지구).
- **NOAA/NSIDC G02202 V6**: Meier 외, NSIDC (사용 날짜: 2023-03-15, 2023-06-15, 2023-09-15, 2024-03-31, 2024-07-24; 단기 두 해 비교만으로 장기 기후 추세를 단정할 수 없음).
- 대용량 원본(`.nc`, `.npz`, `.pt`)은 `.gitignore`의 `data/` 규칙에 따라 Git 저장소에서 자동 제외됩니다.
