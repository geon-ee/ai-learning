"""2024년 해양 안전·물류 다중 데이터 격자 정렬 및 물리 기반 위험지수 산출 스크립트.

주의:
  - 원본 SST 파일(C:\\ocean-ai\\work\\data\\2026-12-21_sst_2024\\sst.day.mean.2024.nc)은 읽기 전용으로만 엽니다.
  - netCDF4가 설치된 Python(예: C:\\Users\\User\\AppData\\Local\\Python\\bin\\python.exe)으로 실행합니다.

입력 데이터:
  - C:\\ocean-ai\\work\\data\\2026-12-21_sst_2024\\sst.day.mean.2024.nc (0.25° OISST v2.1)
  - C:\\ocean-ai\\work\\data\\2026-12-22_maritime_safety_2024\\icec.day.mean.2024.nc (0.25° OISST Ice)
  - C:\\ocean-ai\\work\\data\\2026-12-22_maritime_safety_2024\\air.sig995.2024.nc
  - C:\\ocean-ai\\work\\data\\2026-12-22_maritime_safety_2024\\rhum.sig995.2024.nc
  - C:\\ocean-ai\\work\\data\\2026-12-22_maritime_safety_2024\\uwnd.10m.gauss.2024.nc
  - C:\\ocean-ai\\work\\data\\2026-12-22_maritime_safety_2024\\vwnd.10m.gauss.2024.nc
  - C:\\ocean-ai\\work\\data\\2026-12-22_maritime_safety_2024\\slp.2024.nc
  - C:\\ocean-ai\\work\\data\\2026-12-22_maritime_safety_2024\\ports_marine_2024.json

출력 데이터:
  - C:\\ocean-ai\\work\\data\\2026-12-22_maritime_safety_2024\\maritime_global_1deg_2024.npz
  - C:\\ocean-ai\\work\\data\\2026-12-22_maritime_safety_2024\\maritime_korea_025deg_2024.npz
  - C:\\ocean-ai\\work\\2026-12-22_maritime_safety_2024\\ports_aligned_2024.json
  - C:\\ocean-ai\\work\\2026-12-22_maritime_safety_2024\\ports_summary_2024.csv
  - C:\\ocean-ai\\work\\2026-12-22_maritime_safety_2024\\maritime_stats_2024.json
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import netCDF4 as nc
import numpy as np

OUT_DIR = Path(__file__).resolve().parent
WORK_DIR = OUT_DIR.parent.parent
SST_PATH = WORK_DIR / "data" / "2026-12-21_sst_2024" / "sst.day.mean.2024.nc"
DATA_DIR = WORK_DIR / "data" / "2026-12-22_maritime_safety_2024"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 한반도 · 동북아 고해상도(0.25°) 영역: 22°N ~ 52°N, 112°E ~ 147°E
KOREA_LAT_MIN, KOREA_LAT_MAX = 22.0, 52.0
KOREA_LON_MIN, KOREA_LON_MAX = 112.0, 147.0


def load_ncep_var(nc_path: Path, var_name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """NCEP 일별 NetCDF를 읽어 위도 오름차순 (T, Lat, Lon) float32로 반환."""
    with nc.Dataset(nc_path, mode="r") as ds:
        lat = np.asarray(ds.variables["lat"][:], dtype=np.float64)
        lon = np.asarray(ds.variables["lon"][:], dtype=np.float64) % 360.0
        raw = ds.variables[var_name][:]
        arr = np.ma.filled(raw, np.nan).astype(np.float32)
        # 일부 NCEP 파일은 (time, level, lat, lon) 4차원일 수 있음
        if arr.ndim == 4:
            arr = arr[:, 0, :, :]

    # 위도 오름차순 정렬 (-90 -> +90)
    if lat[0] > lat[-1]:
        lat = lat[::-1].copy()
        arr = arr[:, ::-1, :].copy()

    # 경도 오름차순 정렬 (0 -> 360)
    lon_idx = np.argsort(lon)
    lon = lon[lon_idx]
    arr = arr[:, :, lon_idx]
    return arr, lat, lon


def bilinear_interp_3d(
    src: np.ndarray,
    src_lat: np.ndarray,
    src_lon: np.ndarray,
    tgt_lat: np.ndarray,
    tgt_lon: np.ndarray,
) -> np.ndarray:
    """주기적 경도(0~360°)를 고려한 벡터화 2D 쌍선형 보간 (T, H_t, W_t)."""
    n_t, n_lat_s, n_lon_s = src.shape

    # 위도 인덱스 및 가중치 (src_lat은 오름차순)
    lat_clamped = np.clip(tgt_lat, src_lat[0], src_lat[-1])
    iy1 = np.searchsorted(src_lat, lat_clamped, side="right")
    iy1 = np.clip(iy1, 1, n_lat_s - 1)
    iy0 = iy1 - 1
    wy = ((lat_clamped - src_lat[iy0]) / np.maximum(src_lat[iy1] - src_lat[iy0], 1e-9)).astype(np.float32)

    # 경도 주기 래핑 (src_lon 끝에 src_lon[0] + 360 추가)
    lon_ext = np.concatenate([src_lon, [src_lon[0] + 360.0]])
    tgt_lon_mod = np.mod(tgt_lon, 360.0)
    # src_lon[0]보다 작은 값은 +360
    tgt_lon_adj = np.where(tgt_lon_mod < src_lon[0], tgt_lon_mod + 360.0, tgt_lon_mod)
    ix1_ext = np.searchsorted(lon_ext, tgt_lon_adj, side="right")
    ix1_ext = np.clip(ix1_ext, 1, len(lon_ext) - 1)
    ix0 = (ix1_ext - 1) % n_lon_s
    ix1 = ix1_ext % n_lon_s
    wx = ((tgt_lon_adj - lon_ext[ix1_ext - 1]) / np.maximum(lon_ext[ix1_ext] - lon_ext[ix1_ext - 1], 1e-9)).astype(np.float32)

    out = np.empty((n_t, len(tgt_lat), len(tgt_lon)), dtype=np.float32)
    wy_2d = wy[:, None]
    wx_2d = wx[None, :]
    w00 = (1.0 - wy_2d) * (1.0 - wx_2d)
    w01 = (1.0 - wy_2d) * wx_2d
    w10 = wy_2d * (1.0 - wx_2d)
    w11 = wy_2d * wx_2d

    for t in range(n_t):
        sl = src[t]
        v00 = sl[iy0[:, None], ix0[None, :]]
        v01 = sl[iy0[:, None], ix1[None, :]]
        v10 = sl[iy1[:, None], ix0[None, :]]
        v11 = sl[iy1[:, None], ix1[None, :]]
        out[t] = w00 * v00 + w01 * v01 + w10 * v10 + w11 * v11
    return out


def compute_maritime_indices(
    sst: np.ndarray,
    icec: np.ndarray,
    t_air: np.ndarray,
    rhum: np.ndarray,
    u10: np.ndarray,
    v10: np.ndarray,
    slp: np.ndarray,
    ocean_mask: np.ndarray,
) -> dict[str, np.ndarray]:
    """물리 기반 해양 안전 위험 지수(0~100) 산출."""
    wspd = np.sqrt(u10 * u10 + v10 * v10).astype(np.float32)
    dt_air_sst = (t_air - sst).astype(np.float32)

    # 1) 해무 위험 지수 (0~100): 이류무(T_air > SST) + 증발무(T_air << SST) + 습도 + 약풍
    rh_score = np.clip((rhum - 65.0) / 30.0, 0.0, 1.0)
    adv_fog = np.clip(dt_air_sst / 4.0, 0.0, 1.0) * np.clip((10.0 - dt_air_sst) / 4.5, 0.0, 1.0)
    steam_fog = np.clip((-dt_air_sst - 4.0) / 9.0, 0.0, 1.0) * 0.78
    # 강풍(>9 m/s)은 해무를 난류 혼합으로 소산시킴
    wind_mod = np.clip(1.0 - np.maximum(0.0, wspd - 9.0) / 9.0, 0.15, 1.0)
    fog_risk = (100.0 * rh_score * (0.30 + 0.70 * np.maximum(adv_fog, steam_fog)) * wind_mod).astype(np.float32)

    # 2) 강풍·풍랑·저기압 위험 지수 (0~100)
    # 4 m/s 이하 평온, 14 m/s 이상 풍랑주의보급, 18 m/s 이상 폭풍급
    wind_term = np.clip((wspd - 4.0) / 14.0, 0.0, 1.0)
    # 해면기압 1008 hPa 이하 저기압 발달, 980 hPa급 폭풍/태풍
    lowp_term = np.clip((1008.0 - slp) / 28.0, 0.0, 1.0)
    wind_wave_risk = (100.0 * np.clip(0.76 * wind_term + 0.24 * lowp_term, 0.0, 1.0)).astype(np.float32)

    # 3) 수온·해빙 열/결빙 위험 지수 (0~100)
    # 해빙 농도 (15% 이상 항해 주의, 60% 이상 쇄빙 필요)
    ice_risk = np.clip(icec / 70.0, 0.0, 1.0) * 100.0
    # 선체 착빙(Superstructure icing): SST < 2°C & T_air < -2°C & 강풍
    icing_risk = (
        np.clip((2.0 - sst) / 3.5, 0.0, 1.0)
        * np.clip((-2.0 - t_air) / 10.0, 0.0, 1.0)
        * np.clip((wspd - 6.0) / 10.0, 0.0, 1.0)
        * 90.0
    )
    # 고수온 / 선체 생물부착(Biofouling) & 열스트레스: 26°C 이상 상승, 32°C 심각
    heat_risk = np.clip((sst - 25.5) / 6.5, 0.0, 1.0) * 85.0
    thermal_ice_risk = np.maximum(np.maximum(ice_risk, icing_risk), heat_risk).astype(np.float32)

    # 4) 종합 해양안전 위험 지수 (0~100)
    # 단일 극한 위험이 평균에 희석되지 않도록 max(55%) + 가중평균(45%) 결합
    max_comp = np.maximum(np.maximum(fog_risk, wind_wave_risk), thermal_ice_risk)
    weighted = 0.35 * fog_risk + 0.45 * wind_wave_risk + 0.20 * thermal_ice_risk
    composite_risk = np.clip(0.55 * max_comp + 0.45 * weighted, 0.0, 100.0).astype(np.float32)

    # 육지 마스킹
    land_2d = ~ocean_mask
    for arr in (wspd, dt_air_sst, fog_risk, wind_wave_risk, thermal_ice_risk, composite_risk):
        arr[:, land_2d] = np.nan

    return {
        "wspd": wspd,
        "dt_air_sst": dt_air_sst,
        "fog_risk": fog_risk,
        "wind_wave_risk": wind_wave_risk,
        "thermal_ice_risk": thermal_ice_risk,
        "composite_risk": composite_risk,
    }


def find_nearest_ocean_cell(
    lat_arr: np.ndarray,
    lon_arr: np.ndarray,
    ocean_mask: np.ndarray,
    target_lat: float,
    target_lon_deg: float,
    max_radius: int = 8,
) -> tuple[int, int]:
    """목표 좌표에서 가장 가까운 유효 바다 격자(0.25°)를 탐색."""
    tlon = target_lon_deg % 360.0
    i_lat0 = int(np.argmin(np.abs(lat_arr - target_lat)))
    i_lon0 = int(np.argmin(np.abs(lon_arr - tlon)))
    if ocean_mask[i_lat0, i_lon0]:
        return i_lat0, i_lon0

    best = (i_lat0, i_lon0)
    best_d2 = 1e9
    n_lat, n_lon = ocean_mask.shape
    for r in range(1, max_radius + 1):
        for dy in range(-r, r + 1):
            y = i_lat0 + dy
            if y < 0 or y >= n_lat:
                continue
            for dx in range(-r, r + 1):
                x = (i_lon0 + dx) % n_lon
                if ocean_mask[y, x]:
                    d2 = (lat_arr[y] - target_lat) ** 2 + ((lon_arr[x] - tlon + 180) % 360 - 180) ** 2
                    if d2 < best_d2:
                        best_d2 = d2
                        best = (y, x)
        if best_d2 < 1e9:
            return best
    return best


def main() -> None:
    t0 = time.time()
    print("=== 1. 원본 SST 및 해빙(ICEC) 0.25° 로딩 ===")
    with nc.Dataset(SST_PATH, mode="r") as ds_sst:
        lat_full = np.asarray(ds_sst.variables["lat"][:], dtype=np.float64)
        lon_full = np.asarray(ds_sst.variables["lon"][:], dtype=np.float64) % 360.0
        time_var = ds_sst.variables["time"]
        dates_raw = nc.num2date(time_var[:], time_var.units)
        dates = [f"{d.year:04d}-{d.month:02d}-{d.day:02d}" for d in dates_raw]
        months = np.array([d.month for d in dates_raw], dtype=np.int32)
        n_time = len(dates)

        # 전구 1.0° (stride 4 -> 180x360)
        stride = 4
        lat_g = lat_full[::stride]
        lon_g = lon_full[::stride]
        sst_g = np.ma.filled(ds_sst.variables["sst"][:, ::stride, ::stride], np.nan).astype(np.float32)

        # 한반도·동북아 0.25° 슬라이스
        k_lat_idx = np.where((lat_full >= KOREA_LAT_MIN) & (lat_full <= KOREA_LAT_MAX))[0]
        k_lon_idx = np.where((lon_full >= KOREA_LON_MIN) & (lon_full <= KOREA_LON_MAX))[0]
        lat_k = lat_full[k_lat_idx]
        lon_k = lon_full[k_lon_idx]
        sst_k = np.ma.filled(
            ds_sst.variables["sst"][:, k_lat_idx[0] : k_lat_idx[-1] + 1, k_lon_idx[0] : k_lon_idx[-1] + 1],
            np.nan,
        ).astype(np.float32)

        # 전체 0.25° 바다 마스크 (첫날 + 여름날 합집합)
        sample_valid = ~np.ma.getmaskarray(ds_sst.variables["sst"][0, :, :])
        sample_valid |= ~np.ma.getmaskarray(ds_sst.variables["sst"][200, :, :])
        ocean_mask_full = np.asarray(sample_valid, dtype=bool)

    with nc.Dataset(DATA_DIR / "icec.day.mean.2024.nc", mode="r") as ds_ice:
        ice_g = np.ma.filled(ds_ice.variables["icec"][:, ::stride, ::stride], 0.0).astype(np.float32)
        ice_k = np.ma.filled(
            ds_ice.variables["icec"][:, k_lat_idx[0] : k_lat_idx[-1] + 1, k_lon_idx[0] : k_lon_idx[-1] + 1],
            0.0,
        ).astype(np.float32)
        # 단위 확인: 0..1 비율이면 0..100 %로 변환
        ice_max_check = float(np.nanmax(ice_g))
        ice_scale = 100.0 if ice_max_check <= 1.5 else 1.0
        ice_g = np.clip(np.nan_to_num(ice_g, nan=0.0) * ice_scale, 0.0, 100.0).astype(np.float32)
        ice_k = np.clip(np.nan_to_num(ice_k, nan=0.0) * ice_scale, 0.0, 100.0).astype(np.float32)
        print(f"  ICEC 원본 최대값={ice_max_check:.3f} -> scale={ice_scale}, 0~100% 정규화 완료")

    ocean_mask_g = np.any(~np.isnan(sst_g), axis=0)
    ocean_mask_k = np.any(~np.isnan(sst_k), axis=0)
    # 05 결측값 원칙: 무빙 바다는 0%(유효 관측값으로 분모 포함), 육지만 NaN(제외)
    ice_g[:, ~ocean_mask_g] = np.nan
    ice_k[:, ~ocean_mask_k] = np.nan
    print(f"  전구 1.0°: {sst_g.shape} (바다 {int(ocean_mask_g.sum()):,}칸)")
    print(f"  한반도·동북아 0.25°: {sst_k.shape} (바다 {int(ocean_mask_k.sum()):,}칸)")

    print("\n=== 2. NCEP 2024 기상 재분석 로딩 및 격자 보간 ===")
    air_src, air_lat, air_lon = load_ncep_var(DATA_DIR / "air.sig995.2024.nc", "air")
    if float(np.nanmean(air_src)) > 150.0:
        air_src = air_src - 273.15  # Kelvin -> Celsius

    rh_src, rh_lat, rh_lon = load_ncep_var(DATA_DIR / "rhum.sig995.2024.nc", "rhum")
    rh_src = np.clip(rh_src, 0.0, 100.0)

    u_src, w_lat, w_lon = load_ncep_var(DATA_DIR / "uwnd.10m.gauss.2024.nc", "uwnd")
    v_src, _, _ = load_ncep_var(DATA_DIR / "vwnd.10m.gauss.2024.nc", "vwnd")

    slp_src, slp_lat, slp_lon = load_ncep_var(DATA_DIR / "slp.2024.nc", "slp")
    if float(np.nanmean(slp_src)) > 20000.0:
        slp_src = slp_src / 100.0  # Pa -> hPa

    print(
        f"  단위 확인: T_air={np.nanmean(air_src):.1f}°C, RH={np.nanmean(rh_src):.1f}%, "
        f"SLP={np.nanmean(slp_src):.1f}hPa, U10 std={np.nanstd(u_src):.2f}m/s"
    )

    # 전구 1.0° 보간
    t_air_g = bilinear_interp_3d(air_src, air_lat, air_lon, lat_g, lon_g)
    rhum_g = bilinear_interp_3d(rh_src, rh_lat, rh_lon, lat_g, lon_g)
    u10_g = bilinear_interp_3d(u_src, w_lat, w_lon, lat_g, lon_g)
    v10_g = bilinear_interp_3d(v_src, w_lat, w_lon, lat_g, lon_g)
    slp_g = bilinear_interp_3d(slp_src, slp_lat, slp_lon, lat_g, lon_g)

    # 한반도·동북아 0.25° 보간
    t_air_k = bilinear_interp_3d(air_src, air_lat, air_lon, lat_k, lon_k)
    rhum_k = bilinear_interp_3d(rh_src, rh_lat, rh_lon, lat_k, lon_k)
    u10_k = bilinear_interp_3d(u_src, w_lat, w_lon, lat_k, lon_k)
    v10_k = bilinear_interp_3d(v_src, w_lat, w_lon, lat_k, lon_k)
    slp_k = bilinear_interp_3d(slp_src, slp_lat, slp_lon, lat_k, lon_k)

    print("\n=== 3. 물리 기반 해양안전 위험지수(0~100) 산출 ===")
    idx_g = compute_maritime_indices(sst_g, ice_g, t_air_g, rhum_g, u10_g, v10_g, slp_g, ocean_mask_g)
    idx_k = compute_maritime_indices(sst_k, ice_k, t_air_k, rhum_k, u10_k, v10_k, slp_k, ocean_mask_k)

    for label, idx in [("전구 1.0°", idx_g), ("한반도·동북아 0.25°", idx_k)]:
        print(
            f"  [{label}] 평균 위험도 -> 종합:{np.nanmean(idx['composite_risk']):.1f}, "
            f"해무:{np.nanmean(idx['fog_risk']):.1f}, 풍랑:{np.nanmean(idx['wind_wave_risk']):.1f}, "
            f"열/결빙:{np.nanmean(idx['thermal_ice_risk']):.1f}"
        )

    # NPZ 저장
    print("\n=== 4. 정렬 격자 NPZ 저장 ===")
    np.savez_compressed(
        DATA_DIR / "maritime_global_1deg_2024.npz",
        dates=np.array(dates),
        lat=lat_g.astype(np.float32),
        lon=lon_g.astype(np.float32),
        ocean_mask=ocean_mask_g,
        sst=sst_g,
        icec=ice_g,
        t_air=t_air_g,
        rhum=rhum_g,
        u10=u10_g,
        v10=v10_g,
        wspd=idx_g["wspd"],
        slp=slp_g,
        dt_air_sst=idx_g["dt_air_sst"],
        fog_risk=idx_g["fog_risk"],
        wind_wave_risk=idx_g["wind_wave_risk"],
        thermal_ice_risk=idx_g["thermal_ice_risk"],
        composite_risk=idx_g["composite_risk"],
    )
    np.savez_compressed(
        DATA_DIR / "maritime_korea_025deg_2024.npz",
        dates=np.array(dates),
        lat=lat_k.astype(np.float32),
        lon=lon_k.astype(np.float32),
        ocean_mask=ocean_mask_k,
        sst=sst_k,
        icec=ice_k,
        t_air=t_air_k,
        rhum=rhum_k,
        u10=u10_k,
        v10=v10_k,
        wspd=idx_k["wspd"],
        slp=slp_k,
        dt_air_sst=idx_k["dt_air_sst"],
        fog_risk=idx_k["fog_risk"],
        wind_wave_risk=idx_k["wind_wave_risk"],
        thermal_ice_risk=idx_k["thermal_ice_risk"],
        composite_risk=idx_k["composite_risk"],
    )

    print("\n=== 5. 18개 주요 항만·해협 정밀 시계열 병합 (0.25° SST/ICEC + NCEP + Open-Meteo 실제 파고) ===")
    ports_raw = json.loads((DATA_DIR / "ports_marine_2024.json").read_text(encoding="utf-8"))
    ports_aligned = []
    summary_rows = []

    with nc.Dataset(SST_PATH, mode="r") as ds_sst, nc.Dataset(DATA_DIR / "icec.day.mean.2024.nc", mode="r") as ds_ice:
        for p in ports_raw:
            iy, ix = find_nearest_ocean_cell(lat_full, lon_full, ocean_mask_full, p["lat"], p["lon"])
            p_lat_arr = np.array([lat_full[iy]], dtype=np.float64)
            p_lon_arr = np.array([lon_full[ix]], dtype=np.float64)

            p_sst = np.ma.filled(ds_sst.variables["sst"][:, iy, ix], np.nan).astype(np.float32)
            p_ice = np.ma.filled(ds_ice.variables["icec"][:, iy, ix], 0.0).astype(np.float32)
            p_ice = np.clip(np.nan_to_num(p_ice, nan=0.0) * ice_scale, 0.0, 100.0).astype(np.float32)

            p_tair = bilinear_interp_3d(air_src, air_lat, air_lon, p_lat_arr, p_lon_arr)[:, 0, 0]
            p_rh = bilinear_interp_3d(rh_src, rh_lat, rh_lon, p_lat_arr, p_lon_arr)[:, 0, 0]
            p_u = bilinear_interp_3d(u_src, w_lat, w_lon, p_lat_arr, p_lon_arr)[:, 0, 0]
            p_v = bilinear_interp_3d(v_src, w_lat, w_lon, p_lat_arr, p_lon_arr)[:, 0, 0]
            p_slp = bilinear_interp_3d(slp_src, slp_lat, slp_lon, p_lat_arr, p_lon_arr)[:, 0, 0]

            # 1x1 격자로 물리 위험지수 산출
            p_idx = compute_maritime_indices(
                p_sst[:, None, None],
                p_ice[:, None, None],
                p_tair[:, None, None],
                p_rh[:, None, None],
                p_u[:, None, None],
                p_v[:, None, None],
                p_slp[:, None, None],
                np.ones((1, 1), dtype=bool),
            )
            p_wspd = p_idx["wspd"][:, 0, 0]
            p_dt = p_idx["dt_air_sst"][:, 0, 0]
            p_fog = p_idx["fog_risk"][:, 0, 0]
            p_wind_r = p_idx["wind_wave_risk"][:, 0, 0]
            p_therm = p_idx["thermal_ice_risk"][:, 0, 0]

            # Open-Meteo 실제 파고 통합
            wh = np.array([np.nan if v is None else float(v) for v in p["wave_height_max"]], dtype=np.float32)
            swell = np.array([np.nan if v is None else float(v) for v in p["swell_wave_height_max"]], dtype=np.float32)
            wper = np.array([np.nan if v is None else float(v) for v in p["wave_period_max"]], dtype=np.float32)

            # 실제 파고가 유효하면 파고 기반 풍랑 위험도 결합 (0.5m 이하 0, 5.0m 이상 100)
            wave_obs_risk = np.clip((wh - 0.5) / 4.5, 0.0, 1.0) * 100.0
            has_wave = ~np.isnan(wave_obs_risk)
            p_sea_risk = np.where(has_wave, 0.55 * wave_obs_risk + 0.45 * p_wind_r, p_wind_r).astype(np.float32)

            p_max = np.maximum(np.maximum(p_fog, p_sea_risk), p_therm)
            p_wavg = 0.35 * p_fog + 0.45 * p_sea_risk + 0.20 * p_therm
            p_comp = np.clip(0.55 * p_max + 0.45 * p_wavg, 0.0, 100.0).astype(np.float32)

            def to_list(a: np.ndarray, nd: int = 2) -> list:
                return [None if np.isnan(x) else round(float(x), nd) for x in a]

            high_days = int(np.sum(p_comp >= 55.0))
            fog_days = int(np.sum(p_fog >= 55.0))
            wave_days = int(np.sum(np.nan_to_num(wh, nan=0.0) >= 2.5))
            ice_days = int(np.sum(p_ice >= 15.0))
            peak_day_idx = int(np.nanargmax(p_comp))

            # 주 위험 요인 판별
            means = {"해무": float(np.nanmean(p_fog)), "풍랑·강풍": float(np.nanmean(p_sea_risk)), "수온·해빙": float(np.nanmean(p_therm))}
            dominant = max(means, key=means.get)

            ports_aligned.append(
                {
                    "id": p["id"],
                    "name_ko": p["name_ko"],
                    "name_en": p["name_en"],
                    "region": p["region"],
                    "lat": p["lat"],
                    "lon": p["lon"],
                    "grid_lat": round(float(lat_full[iy]), 3),
                    "grid_lon": round(float(lon_full[ix]), 3),
                    "desc": p["desc"],
                    "dominant_hazard": dominant,
                    "stats": {
                        "mean_composite": round(float(np.nanmean(p_comp)), 1),
                        "max_composite": round(float(np.nanmax(p_comp)), 1),
                        "peak_date": dates[peak_day_idx],
                        "high_risk_days": high_days,
                        "fog_alert_days": fog_days,
                        "high_wave_days": wave_days,
                        "ice_alert_days": ice_days,
                        "mean_sst": round(float(np.nanmean(p_sst)), 2),
                        "max_wave_m": round(float(np.nanmax(wh)), 2) if np.any(has_wave) else None,
                        "mean_wave_m": round(float(np.nanmean(wh)), 2) if np.any(has_wave) else None,
                        "valid_wave_days": int(np.sum(has_wave)),
                    },
                    "series": {
                        "sst": to_list(p_sst, 2),
                        "icec": to_list(p_ice, 1),
                        "t_air": to_list(p_tair, 2),
                        "dt_air_sst": to_list(p_dt, 2),
                        "rhum": to_list(p_rh, 1),
                        "u10": to_list(p_u, 2),
                        "v10": to_list(p_v, 2),
                        "wspd": to_list(p_wspd, 2),
                        "slp": to_list(p_slp, 1),
                        "wave_m": to_list(wh, 2),
                        "swell_m": to_list(swell, 2),
                        "wave_period_s": to_list(wper, 1),
                        "fog_risk": to_list(p_fog, 1),
                        "sea_risk": to_list(p_sea_risk, 1),
                        "thermal_ice_risk": to_list(p_therm, 1),
                        "composite_risk": to_list(p_comp, 1),
                    },
                }
            )
            summary_rows.append(
                {
                    "id": p["id"],
                    "name_ko": p["name_ko"],
                    "region": p["region"],
                    "dominant_hazard": dominant,
                    "mean_composite": round(float(np.nanmean(p_comp)), 1),
                    "max_composite": round(float(np.nanmax(p_comp)), 1),
                    "peak_date": dates[peak_day_idx],
                    "high_risk_days_ge55": high_days,
                    "fog_alert_days_ge55": fog_days,
                    "high_wave_days_ge2_5m": wave_days,
                    "ice_alert_days_ge15pct": ice_days,
                    "mean_sst_c": round(float(np.nanmean(p_sst)), 2),
                    "max_wave_m": round(float(np.nanmax(wh)), 2) if np.any(has_wave) else "",
                }
            )

    (OUT_DIR / "ports_aligned_2024.json").write_text(
        json.dumps({"dates": dates, "ports": ports_aligned}, ensure_ascii=False),
        encoding="utf-8",
    )
    with open(OUT_DIR / "ports_summary_2024.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    print("\n=== 6. 연간·월별·권역별 요약 통계 및 TOP 10 위험 이벤트 저장 ===")
    def region_daily_summary(comp: np.ndarray, fog: np.ndarray, ww: np.ndarray, ti: np.ndarray, mask: np.ndarray) -> dict:
        n_oc = int(mask.sum())
        daily_mean = [round(float(np.nanmean(comp[t])), 2) for t in range(n_time)]
        daily_fog = [round(float(np.nanmean(fog[t])), 2) for t in range(n_time)]
        daily_ww = [round(float(np.nanmean(ww[t])), 2) for t in range(n_time)]
        daily_ti = [round(float(np.nanmean(ti[t])), 2) for t in range(n_time)]
        daily_high_pct = [round(float(np.sum(comp[t] >= 55.0) / n_oc * 100.0), 2) for t in range(n_time)]

        # 월별 평균
        monthly = []
        for m in range(1, 13):
            m_idx = np.where(months == m)[0]
            monthly.append(
                {
                    "month": m,
                    "composite": round(float(np.nanmean(comp[m_idx])), 2),
                    "fog": round(float(np.nanmean(fog[m_idx])), 2),
                    "wind_wave": round(float(np.nanmean(ww[m_idx])), 2),
                    "thermal_ice": round(float(np.nanmean(ti[m_idx])), 2),
                    "high_risk_pct": round(float(np.mean([daily_high_pct[i] for i in m_idx])), 2),
                }
            )

        # TOP 10 위험일 (최소 5일 간격 비최대 억제)
        order = np.argsort(daily_high_pct)[::-1]
        top_events = []
        for t in order:
            if all(abs(int(t) - ev["day_idx"]) >= 5 for ev in top_events):
                top_events.append(
                    {
                        "day_idx": int(t),
                        "date": dates[int(t)],
                        "mean_composite": daily_mean[int(t)],
                        "high_risk_pct": daily_high_pct[int(t)],
                        "mean_fog": daily_fog[int(t)],
                        "mean_wind_wave": daily_ww[int(t)],
                        "mean_thermal_ice": daily_ti[int(t)],
                    }
                )
            if len(top_events) >= 10:
                break

        hi_grid_days_3d = int(np.sum(comp[:, mask] >= 55.0))
        total_ocean_grid_days_3d = int(n_oc * n_time)
        return {
            "ocean_cells": n_oc,
            "days": n_time,
            "high_risk_grid_days_3d": hi_grid_days_3d,
            "total_ocean_grid_days_3d": total_ocean_grid_days_3d,
            "high_risk_grid_days_3d_pct": round(hi_grid_days_3d / max(total_ocean_grid_days_3d, 1) * 100.0, 2),
            "daily_mean_composite": daily_mean,
            "daily_mean_fog": daily_fog,
            "daily_mean_wind_wave": daily_ww,
            "daily_mean_thermal_ice": daily_ti,
            "daily_high_risk_pct": daily_high_pct,
            "monthly": monthly,
            "top10_events": top_events,
        }

    stats_payload = {
        "dates": dates,
        "global": region_daily_summary(
            idx_g["composite_risk"], idx_g["fog_risk"], idx_g["wind_wave_risk"], idx_g["thermal_ice_risk"], ocean_mask_g
        ),
        "korea": region_daily_summary(
            idx_k["composite_risk"], idx_k["fog_risk"], idx_k["wind_wave_risk"], idx_k["thermal_ice_risk"], ocean_mask_k
        ),
        "ports_summary": summary_rows,
    }
    (OUT_DIR / "maritime_stats_2024.json").write_text(
        json.dumps(stats_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"\n완료! 총 소요 시간: {time.time() - t0:.1f}초")
    print("항만별 요약 상위 5 (고위험일수 기준):")
    for r in sorted(summary_rows, key=lambda x: x["high_risk_days_ge55"], reverse=True)[:5]:
        print(
            f"  - {r['name_ko']} ({r['region']}): 고위험 {r['high_risk_days_ge55']}일, "
            f"평균 {r['mean_composite']}, 최고 {r['max_composite']} ({r['peak_date']}), 주위험={r['dominant_hazard']}"
        )


if __name__ == "__main__":
    main()
