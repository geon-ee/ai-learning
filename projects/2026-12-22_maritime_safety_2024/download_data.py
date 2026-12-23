"""2024년 해양 안전·물류 프로젝트용 공개 데이터 다운로드 스크립트.

원본 SST 파일(C:\\ocean-ai\\work\\data\\2026-12-21_sst_2024\\sst.day.mean.2024.nc)은 수정하지 않고,
추가 공개 데이터만 C:\\ocean-ai\\work\\data\\2026-12-22_maritime_safety_2024\\ 아래에 저장합니다.

다운로드 대상 (모두 무료, API 키 불필요):
1. NOAA PSL 2024 전구 일별 재분석 NetCDF 6종
   - icec.day.mean.2024.nc       : 0.25° 해빙 농도 (OISST 동일 격자)
   - air.sig995.2024.nc          : 지표/해상 기온 (NCEP Reanalysis 1)
   - rhum.sig995.2024.nc         : 지표/해상 상대습도
   - uwnd.10m.gauss.2024.nc      : 10m 동서 풍속 (u)
   - vwnd.10m.gauss.2024.nc      : 10m 남북 풍속 (v)
   - slp.2024.nc                 : 해면기압
2. Open-Meteo Marine Archive API (2024-01-01 ~ 2024-12-31)
   - 한반도·동북아 9곳 + 글로벌 주요 초크포인트 9곳 = 18개 항만·해협의
     실제 일별 유의파고, 너울, 파주기 데이터
3. NOAA/NSIDC G02202 V6 북반구 일별 해빙 농도 원본 (2일차 교차검산용, 5일치 ~2.2 MB)
   - 2023-03-15, 2023-06-15, 2023-09-15 (바렌츠·카라해 계절 변화 대조)
   - 2024-03-31 (베링 해협 북극항로 동절기 피크 교차검산)
   - 2024-07-24 (2일차 seaice_cells.csv 0% vs 빈칸(255) QA 필터 검산)
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent
DATA_DIR = OUT_DIR.parent.parent / "data" / "2026-12-22_maritime_safety_2024"
DATA_DIR.mkdir(parents=True, exist_ok=True)

NOAA_FILES = [
    (
        "icec.day.mean.2024.nc",
        "https://downloads.psl.noaa.gov/Datasets/noaa.oisst.v2.highres/icec.day.mean.2024.nc",
    ),
    (
        "air.sig995.2024.nc",
        "https://downloads.psl.noaa.gov/Datasets/ncep.reanalysis.dailyavgs/surface/air.sig995.2024.nc",
    ),
    (
        "rhum.sig995.2024.nc",
        "https://downloads.psl.noaa.gov/Datasets/ncep.reanalysis.dailyavgs/surface/rhum.sig995.2024.nc",
    ),
    (
        "uwnd.10m.gauss.2024.nc",
        "https://downloads.psl.noaa.gov/Datasets/ncep.reanalysis.dailyavgs/surface_gauss/uwnd.10m.gauss.2024.nc",
    ),
    (
        "vwnd.10m.gauss.2024.nc",
        "https://downloads.psl.noaa.gov/Datasets/ncep.reanalysis.dailyavgs/surface_gauss/vwnd.10m.gauss.2024.nc",
    ),
    (
        "slp.2024.nc",
        "https://downloads.psl.noaa.gov/Datasets/ncep.reanalysis.dailyavgs/surface/slp.2024.nc",
    ),
]

# 2일차 북극 해빙 원본 교차검산용 NOAA/NSIDC G02202 V6 (25 km 극투영 일별 파일)
NSIDC_DIR = DATA_DIR / "nsidc_g02202"
NSIDC_SEAICE_FILES = [
    (
        "sic_psn25_20230315_F17_v06r00.nc",
        "https://noaadata.apps.nsidc.org/NOAA/G02202_V6/north/daily/2023/sic_psn25_20230315_F17_v06r00.nc",
    ),
    (
        "sic_psn25_20230615_F17_v06r00.nc",
        "https://noaadata.apps.nsidc.org/NOAA/G02202_V6/north/daily/2023/sic_psn25_20230615_F17_v06r00.nc",
    ),
    (
        "sic_psn25_20230915_F17_v06r00.nc",
        "https://noaadata.apps.nsidc.org/NOAA/G02202_V6/north/daily/2023/sic_psn25_20230915_F17_v06r00.nc",
    ),
    (
        "sic_psn25_20240331_F17_v06r00.nc",
        "https://noaadata.apps.nsidc.org/NOAA/G02202_V6/north/daily/2024/sic_psn25_20240331_F17_v06r00.nc",
    ),
    (
        "sic_psn25_20240724_F17_v06r00.nc",
        "https://noaadata.apps.nsidc.org/NOAA/G02202_V6/north/daily/2024/sic_psn25_20240724_F17_v06r00.nc",
    ),
]

# (id, 한글명, 영문명, 권역, 위도, 경도[-180..180], 설명)
PORTS = [
    # 한반도 · 동북아 (9)
    ("incheon", "인천항 외해", "Incheon", "korea", 37.25, 126.15, "서해 해무 최다발·수도권 물류 관문"),
    ("pyeongtaek", "평택·당진 외해", "Pyeongtaek", "korea", 36.95, 126.25, "자동차·LNG 핵심 항만, 서해 해무 구간"),
    ("mokpo", "목포·진도 해역", "Mokpo-Jindo", "korea", 34.45, 125.90, "남서해 짙은 해무·강한 조류 구간"),
    ("jeju", "제주 해협", "Jeju Strait", "korea", 33.70, 126.55, "태풍 북상 길목·고파랑 관측 해역"),
    ("busan", "부산항·대한해협", "Busan", "korea", 34.85, 129.15, "국내 최대 컨테이너 허브·동남권 항로"),
    ("ulsan", "울산·동해남부", "Ulsan", "korea", 35.40, 129.60, "에너지·액체화물 거점, 동해안 풍랑"),
    ("pohang", "포항·동해중부", "Pohang", "korea", 36.15, 129.70, "동해 겨울 강풍·너울성 파도 빈발"),
    ("shanghai", "상하이·양산 외해", "Shanghai", "korea", 30.75, 122.50, "세계 1위 컨테이너항·동중국해 항로"),
    ("tokyo", "도쿄만·요코하마 외해", "Tokyo-Yokohama", "korea", 34.90, 139.95, "쿠로시오 해류·태풍 통과 구간"),
    # 글로벌 초크포인트 · 주요 항만 (9)
    ("singapore", "싱가포르·말라카", "Singapore-Malacca", "global", 1.25, 103.85, "아시아-유럽 핵심 해협, 고수온·교통 밀집"),
    ("hormuz", "호르무즈 해협", "Strait of Hormuz", "global", 26.45, 56.45, "글로벌 원유·LNG 핵심 통로, 초고수온"),
    ("suez", "수에즈·포트사이드 외해", "Suez-Port Said", "global", 31.50, 32.35, "유럽-아시아 단축 항로 북쪽 관문(지중해측)"),
    ("bab_el_mandeb", "바브엘만데브 해협", "Bab el-Mandeb", "global", 12.55, 43.35, "홍해-아덴만 연결, 계절풍 강풍"),
    ("panama", "파나마 운하(태평양)", "Panama Canal", "global", 8.65, -79.55, "미주 동서 연결 관문"),
    ("dover", "도버 해협·북해", "Dover-Rotterdam", "global", 51.10, 1.55, "유럽 최대 해상 물동량, 겨울 폭풍·해무"),
    ("good_hope", "희망봉 해역", "Cape of Good Hope", "global", -34.80, 18.35, "수에즈 우회 핵심 항로, 남대양 초고파랑"),
    ("bering", "베링 해협(북극항로)", "Bering Strait", "global", 65.70, -168.80, "북극항로(NSR) 관문, 동절기 해빙·결빙"),
    ("la_longbeach", "LA·롱비치 외해", "LA-Long Beach", "global", 33.55, -118.35, "태평양 횡단 미주 최대 물류 관문"),
]


def download_file(url: str, dest: Path, max_retries: int = 4) -> None:
    if dest.exists() and dest.stat().st_size > 100_000:
        print(f"[SKIP] 이미 존재: {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            print(f"[GET ] ({attempt}/{max_retries}) {dest.name} <- {url}", flush=True)
            req = urllib.request.Request(url, headers={"User-Agent": "ocean-ai-maritime-safety/1.0"})
            t0 = time.time()
            with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as f:
                done = 0
                while True:
                    chunk = resp.read(1024 * 512)
                    if not chunk:
                        break
                    f.write(chunk)
                    done += len(chunk)
            tmp.replace(dest)
            dt = time.time() - t0
            print(f"[DONE] {dest.name}: {done / 1e6:.1f} MB ({dt:.1f}s)", flush=True)
            return
        except Exception as e:
            last_err = e
            print(f"[WARN] {dest.name} 실패 ({attempt}/{max_retries}): {e}", flush=True)
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            if attempt < max_retries:
                wait = 4 * attempt
                print(f"       {wait}초 후 재시도...", flush=True)
                time.sleep(wait)
    raise RuntimeError(f"{dest.name} 다운로드 최종 실패: {last_err}")


def fetch_open_meteo_ports() -> None:
    out_json = DATA_DIR / "ports_marine_2024.json"
    if out_json.exists() and out_json.stat().st_size > 50_000:
        print(f"[SKIP] 이미 존재: {out_json.name} ({out_json.stat().st_size / 1e3:.1f} KB)")
        return

    results = []
    base = "https://marine-api.open-meteo.com/v1/marine"
    for pid, ko, en, region, lat, lon, desc in PORTS:
        params = urllib.parse.urlencode(
            {
                "latitude": lat,
                "longitude": lon,
                "start_date": "2024-01-01",
                "end_date": "2024-12-31",
                "daily": "wave_height_max,wind_wave_height_max,swell_wave_height_max,wave_period_max",
                "timezone": "UTC",
            }
        )
        url = f"{base}?{params}"
        print(f"[API ] Open-Meteo Marine: {ko} ({lat}, {lon})")
        data = None
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "ocean-ai-maritime-safety/1.0"})
                with urllib.request.urlopen(req, timeout=45) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                break
            except Exception as e:
                print(f"  재시도 {attempt + 1}/3 ({e})")
                time.sleep(1.5)
        if data is None or "daily" not in data:
            raise RuntimeError(f"Open-Meteo Marine 조회 실패: {pid}")

        daily = data["daily"]
        wh = daily.get("wave_height_max", [])
        valid_cnt = sum(v is not None for v in wh)
        print(f"  -> {len(wh)}일 수신 (유효 파고: {valid_cnt}일, 최대: {max((v for v in wh if v is not None), default=0):.2f}m)")
        results.append(
            {
                "id": pid,
                "name_ko": ko,
                "name_en": en,
                "region": region,
                "lat": lat,
                "lon": lon,
                "desc": desc,
                "api_lat": data.get("latitude"),
                "api_lon": data.get("longitude"),
                "dates": daily["time"],
                "wave_height_max": daily.get("wave_height_max"),
                "wind_wave_height_max": daily.get("wind_wave_height_max"),
                "swell_wave_height_max": daily.get("swell_wave_height_max"),
                "wave_period_max": daily.get("wave_period_max"),
            }
        )
        time.sleep(0.25)

    out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] 항만 파고 저장 완료: {out_json} ({out_json.stat().st_size / 1e3:.1f} KB)")


def main() -> None:
    print("=== 1. Open-Meteo Marine 2024 항만·해협 파고 다운로드 ===", flush=True)
    fetch_open_meteo_ports()
    print("\n=== 2. NOAA PSL 2024 전구 재분석 NetCDF 다운로드 ===", flush=True)
    for fname, url in NOAA_FILES:
        download_file(url, DATA_DIR / fname)
    print("\n=== 3. NOAA/NSIDC G02202 V6 북극 해빙 원본 다운로드 (2일차 교차검산용) ===", flush=True)
    NSIDC_DIR.mkdir(parents=True, exist_ok=True)
    for fname, url in NSIDC_SEAICE_FILES:
        download_file(url, NSIDC_DIR / fname)
    print("\n모든 데이터 다운로드 완료!", flush=True)


if __name__ == "__main__":
    main()
