"""2024년 한반도 주변 해수면 온도(SST) 분석 그래프(PNG)와 HTML 리포트 생성 스크립트.

원본 NetCDF 파일은 읽기 전용으로만 열며 수정하지 않습니다.

생성 파일:
  - sst_2024_sea_comparison.png : 동해·서해·남해 대표 지점 일별/월평균 수온 비교
  - sst_2024_hot_days.png       : 고수온 일수(≥28°C) 공간 분포 지도
  - sst_2024_annual_range.png   : 연교차(연중 최고 − 최저) 공간 분포 지도
  - sst_2024_daily_change.png   : 일일 수온 변동폭(ΔSST) 및 급변 이벤트 그래프
  - sst_2024_report.html        : 위 결과와 GIF를 묶은 통합 HTML 리포트
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import netCDF4 as nc
import numpy as np

# --- 바꿀 수 있는 설정 ---
OUT_DIR = Path(__file__).resolve().parent
DATA_DIR = OUT_DIR.parent.parent / "data" / "2026-12-21_sst_2024"
NC_PATH = DATA_DIR / "sst.day.mean.2024.nc"
GIF_NAME = "sst_2024_korea_monthly.gif"

OUT_PNG = OUT_DIR / "sst_2024_sea_comparison.png"
OUT_HOT_PNG = OUT_DIR / "sst_2024_hot_days.png"
OUT_RANGE_PNG = OUT_DIR / "sst_2024_annual_range.png"
OUT_DIFF_PNG = OUT_DIR / "sst_2024_daily_change.png"
OUT_HTML = OUT_DIR / "sst_2024_report.html"

LAT_MIN, LAT_MAX = 28.0, 46.0
LON_MIN, LON_MAX = 118.0, 138.0
HOT_THRESHOLD = 28.0
EXTREME_THRESHOLD = 30.0
EXTREME_HIGH_CELL = 33.0
FREEZE_FLOOR = -1.8

# 대표 지점 (해역명, 영문 라벨, 위도, 경도, 선 색상)
STATIONS = [
    ("동해", "East Sea", 37.5, 130.0, "#1d4ed8"),
    ("서해", "West Sea", 36.0, 125.0, "#059669"),
    ("남해", "South Sea", 34.0, 128.0, "#dc2626"),
]
# ------------------------


def nearest_index(arr: np.ndarray, target: float) -> int:
    return int(np.argmin(np.abs(arr - target)))


def max_consecutive_true(mask: np.ndarray) -> int:
    best = 0
    cur = 0
    for val in mask:
        if val:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best


def main() -> None:
    if not NC_PATH.exists():
        raise FileNotFoundError(f"파일을 찾을 수 없습니다: {NC_PATH}")

    with nc.Dataset(NC_PATH, mode="r") as ds:
        lat = np.asarray(ds.variables["lat"][:])
        lon = np.asarray(ds.variables["lon"][:])
        time_var = ds.variables["time"]
        dates_raw = nc.num2date(time_var[:], time_var.units)
        date_strs = [f"{d.year:04d}-{d.month:02d}-{d.day:02d}" for d in dates_raw]
        dates = np.array([np.datetime64(s) for s in date_strs])
        months = np.array([d.month for d in dates_raw])

        sst_var = ds.variables["sst"]
        valid_range = getattr(sst_var, "valid_range", None)
        valid_range_str = (
            f"{float(valid_range[0]):.1f} ~ {float(valid_range[1]):.1f}°C"
            if valid_range is not None
            else "정보 없음"
        )

        # 한반도 주변 영역 전체(366일) 읽기
        lat_idx = np.where((lat >= LAT_MIN) & (lat <= LAT_MAX))[0]
        lon_idx = np.where((lon >= LON_MIN) & (lon <= LON_MAX))[0]
        lat_sub = lat[lat_idx]
        lon_sub = lon[lon_idx]
        area_raw = sst_var[:, lat_idx, lon_idx]
        area_sub = np.ma.filled(area_raw, np.nan).astype(np.float32)

        # 영역 월평균 계산
        area_monthly = []
        for m in range(1, 13):
            with np.errstate(all="ignore"):
                area_monthly.append(float(np.nanmean(area_sub[months == m])))

        # 데이터 품질 및 영역 이상치/극값 분석
        area_nan_pct = float(np.isnan(area_sub).mean() * 100.0)
        valid_mask = ~np.isnan(area_sub)
        ocean_cell_mask = np.any(valid_mask, axis=0)

        max_flat_idx = np.unravel_index(np.nanargmax(area_sub), area_sub.shape)
        min_flat_idx = np.unravel_index(np.nanargmin(area_sub), area_sub.shape)
        area_max_val = float(area_sub[max_flat_idx])
        area_max_date = date_strs[max_flat_idx[0]]
        area_max_lat = float(lat_sub[max_flat_idx[1]])
        area_max_lon = float(lon_sub[max_flat_idx[2]])

        area_min_val = float(area_sub[min_flat_idx])
        area_min_date = date_strs[min_flat_idx[0]]
        area_min_lat = float(lat_sub[min_flat_idx[1]])
        area_min_lon = float(lon_sub[min_flat_idx[2]])

        with np.errstate(all="ignore"):
            cells_below_freeze = int(np.sum(area_sub < FREEZE_FLOOR))
            cells_at_freeze = int(np.sum(area_sub <= FREEZE_FLOOR + 1e-4))
            cells_above_33 = int(np.sum(area_sub > EXTREME_HIGH_CELL))
            days_any_30 = int(np.sum(np.any(area_sub >= EXTREME_THRESHOLD, axis=(1, 2))))

            # 고수온 일수(>=28°C) 및 연교차 공간 분포 계산
            hot_days_map = np.sum(area_sub >= HOT_THRESHOLD, axis=0).astype(np.float32)
            hot_days_map[~ocean_cell_mask] = np.nan

            cell_max = np.nanmax(area_sub, axis=0)
            cell_min = np.nanmin(area_sub, axis=0)
            annual_range_map = (cell_max - cell_min).astype(np.float32)
            annual_range_map[~ocean_cell_mask] = np.nan

        range_max_idx = np.unravel_index(np.nanargmax(annual_range_map), annual_range_map.shape)
        range_max_val = float(annual_range_map[range_max_idx])
        range_max_lat = float(lat_sub[range_max_idx[0]])
        range_max_lon = float(lon_sub[range_max_idx[1]])

        hot_max_idx = np.unravel_index(np.nanargmax(hot_days_map), hot_days_map.shape)
        hot_max_val = int(hot_days_map[hot_max_idx])
        hot_max_lat = float(lat_sub[hot_max_idx[0]])
        hot_max_lon = float(lon_sub[hot_max_idx[1]])

        # 대표 지점 시계열 추출 및 이상 변동 분석
        station_data = []
        for ko_name, en_name, t_lat, t_lon, color in STATIONS:
            i_lat = nearest_index(lat, t_lat)
            i_lon = nearest_index(lon, t_lon)
            actual_lat = float(lat[i_lat])
            actual_lon = float(lon[i_lon])
            raw_series = sst_var[:, i_lat, i_lon]
            series = np.ma.filled(raw_series, np.nan).astype(np.float64)

            if np.all(np.isnan(series)):
                raise ValueError(
                    f"{ko_name} 지점({actual_lat:.3f}, {actual_lon:.3f})이 결측(육지)입니다."
                )

            monthly_vals = [float(np.nanmean(series[months == m])) for m in range(1, 13)]
            monthly_dates = np.array(
                [np.datetime64(f"2024-{m:02d}-15") for m in range(1, 13)]
            )
            diff_series = np.diff(series)
            i_jump = int(np.nanargmax(diff_series))
            i_drop = int(np.nanargmin(diff_series))
            i_peak = int(np.nanargmax(series))
            i_trough = int(np.nanargmin(series))

            hot28_mask = series >= HOT_THRESHOLD
            hot30_mask = series >= EXTREME_THRESHOLD

            station_data.append(
                {
                    "ko": ko_name,
                    "en": en_name,
                    "lat": actual_lat,
                    "lon": actual_lon,
                    "color": color,
                    "daily": series,
                    "diff": diff_series,
                    "monthly": monthly_vals,
                    "monthly_dates": monthly_dates,
                    "nan_count": int(np.isnan(series).sum()),
                    "mean": float(np.nanmean(series)),
                    "min": float(np.nanmin(series)),
                    "max": float(np.nanmax(series)),
                    "trough_date": date_strs[i_trough],
                    "peak_date": date_strs[i_peak],
                    "min_month": int(np.argmin(monthly_vals)) + 1,
                    "max_month": int(np.argmax(monthly_vals)) + 1,
                    "range_monthly": float(max(monthly_vals) - min(monthly_vals)),
                    "hot28_days": int(hot28_mask.sum()),
                    "hot28_streak": max_consecutive_true(hot28_mask),
                    "hot30_days": int(hot30_mask.sum()),
                    "jump_val": float(diff_series[i_jump]),
                    "jump_date": f"{date_strs[i_jump]} → {date_strs[i_jump + 1]}",
                    "jump_dt": dates[i_jump + 1],
                    "drop_val": float(diff_series[i_drop]),
                    "drop_date": f"{date_strs[i_drop]} → {date_strs[i_drop + 1]}",
                    "drop_dt": dates[i_drop + 1],
                }
            )

    lon_grid, lat_grid = np.meshgrid(lon_sub, lat_sub)
    aspect_ratio = 1.0 / np.cos(np.deg2rad((LAT_MIN + LAT_MAX) / 2.0))

    # --- 1) 동해·서해·남해 수온 비교 그래프 저장 ---
    fig, ax = plt.subplots(figsize=(9.2, 5.2), dpi=150)
    for st in station_data:
        ax.plot(dates, st["daily"], color=st["color"], linewidth=0.9, alpha=0.28)
        ax.plot(
            st["monthly_dates"],
            st["monthly"],
            color=st["color"],
            linewidth=2.2,
            marker="o",
            markersize=4.5,
            label=(
                f"{st['en']} ({st['lat']:.2f}°N, {st['lon']:.2f}°E)  "
                f"mean {st['mean']:.1f}°C | range {st['min']:.1f}–{st['max']:.1f}°C"
            ),
        )

    ax.axhline(
        HOT_THRESHOLD,
        color="#f97316",
        linestyle="--",
        linewidth=0.9,
        alpha=0.75,
        label=f"{HOT_THRESHOLD:.0f}°C high-SST threshold",
    )
    ax.set_title(
        "2024 SST Comparison: East Sea vs West Sea vs South Sea\n"
        "(Faint line: daily SST / Bold line with dots: monthly mean)",
        fontsize=12,
        pad=12,
    )
    ax.set_xlabel("Date (2024)")
    ax.set_ylabel("Sea Surface Temperature (°C)")
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.set_xlim(np.datetime64("2024-01-01"), np.datetime64("2024-12-31"))
    ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.6)
    ax.legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="white", framealpha=0.92)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=150)
    plt.close(fig)
    print("저장 완료:", OUT_PNG)

    # --- 2) 고수온 일수(>=28°C) 공간 분포 지도 ---
    hot_cmap = plt.get_cmap("YlOrRd").copy()
    hot_cmap.set_bad(color="#d9d9d9")
    fig, ax = plt.subplots(figsize=(7.6, 6.2), dpi=150)
    mesh = ax.pcolormesh(
        lon_grid,
        lat_grid,
        hot_days_map,
        cmap=hot_cmap,
        vmin=0,
        vmax=float(np.nanmax(hot_days_map)),
        shading="auto",
    )
    cbar = fig.colorbar(mesh, ax=ax, pad=0.03, shrink=0.9)
    cbar.set_label(f"Days with SST ≥ {HOT_THRESHOLD:.0f}°C")
    for st in station_data:
        ax.scatter(st["lon"], st["lat"], s=58, color=st["color"], edgecolor="white", linewidth=1.2, zorder=5)
        ax.annotate(
            f"{st['en']}\n{st['hot28_days']}d",
            (st["lon"], st["lat"]),
            xytext=(6, 4),
            textcoords="offset points",
            fontsize=8,
            fontweight="bold",
            color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=st["color"], alpha=0.88),
        )
    ax.set_title(
        f"2024 High-SST Days (SST ≥ {HOT_THRESHOLD:.0f}°C) around Korean Peninsula\n"
        f"Area Max: {hot_max_val} days at ({hot_max_lat:.2f}°N, {hot_max_lon:.2f}°E)",
        fontsize=11.5,
        pad=10,
    )
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_xlim(LON_MIN, LON_MAX)
    ax.set_ylim(LAT_MIN, LAT_MAX)
    ax.set_aspect(aspect_ratio)
    ax.grid(True, linestyle=":", linewidth=0.45, color="black", alpha=0.35)
    fig.tight_layout()
    fig.savefig(OUT_HOT_PNG, dpi=150)
    plt.close(fig)
    print("저장 완료:", OUT_HOT_PNG)

    # --- 3) 연교차(연중 최고 − 최저) 공간 분포 지도 ---
    rng_cmap = plt.get_cmap("magma_r").copy()
    rng_cmap.set_bad(color="#d9d9d9")
    fig, ax = plt.subplots(figsize=(7.6, 6.2), dpi=150)
    mesh = ax.pcolormesh(
        lon_grid,
        lat_grid,
        annual_range_map,
        cmap=rng_cmap,
        vmin=float(np.nanpercentile(annual_range_map, 2)),
        vmax=float(np.nanmax(annual_range_map)),
        shading="auto",
    )
    contours = ax.contour(
        lon_grid,
        lat_grid,
        annual_range_map,
        levels=np.arange(10, 35, 5),
        colors="black",
        linewidths=0.45,
        alpha=0.5,
    )
    ax.clabel(contours, fmt="%d°C", fontsize=7, inline=True)
    cbar = fig.colorbar(mesh, ax=ax, pad=0.03, shrink=0.9)
    cbar.set_label("Annual SST Range: Max − Min (°C)")
    for st in station_data:
        daily_range = st["max"] - st["min"]
        ax.scatter(st["lon"], st["lat"], s=58, color=st["color"], edgecolor="white", linewidth=1.2, zorder=5)
        ax.annotate(
            f"{st['en']}\n{daily_range:.1f}°C",
            (st["lon"], st["lat"]),
            xytext=(6, 4),
            textcoords="offset points",
            fontsize=8,
            fontweight="bold",
            color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=st["color"], alpha=0.88),
        )
    ax.set_title(
        "2024 Annual SST Range (Daily Max − Min)\n"
        f"Area Max: {range_max_val:.1f}°C at ({range_max_lat:.2f}°N, {range_max_lon:.2f}°E)",
        fontsize=11.5,
        pad=10,
    )
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_xlim(LON_MIN, LON_MAX)
    ax.set_ylim(LAT_MIN, LAT_MAX)
    ax.set_aspect(aspect_ratio)
    ax.grid(True, linestyle=":", linewidth=0.45, color="black", alpha=0.35)
    fig.tight_layout()
    fig.savefig(OUT_RANGE_PNG, dpi=150)
    plt.close(fig)
    print("저장 완료:", OUT_RANGE_PNG)

    # --- 4) 일일 수온 변동폭(ΔSST) 및 급변 이벤트 그래프 ---
    diff_dates = dates[1:]
    fig, ax = plt.subplots(figsize=(9.6, 5.2), dpi=150)
    ax.axhline(0.0, color="#64748b", linewidth=0.9, alpha=0.8)
    for st in station_data:
        ax.plot(
            diff_dates,
            st["diff"],
            color=st["color"],
            linewidth=0.9,
            alpha=0.68,
            label=f"{st['en']} (max {st['jump_val']:+.2f}°C / min {st['drop_val']:+.2f}°C)",
        )
        # 최대 급등·급락 마커
        ax.scatter(
            [st["jump_dt"], st["drop_dt"]],
            [st["jump_val"], st["drop_val"]],
            color=st["color"],
            edgecolor="white",
            s=46,
            linewidth=0.9,
            zorder=5,
        )

    # 동해·서해 9/20→21 동시 급락 강조
    east, west = station_data[0], station_data[1]
    if east["drop_dt"] == west["drop_dt"]:
        ax.axvline(east["drop_dt"], color="#0f172a", linestyle="--", linewidth=0.8, alpha=0.45)
        ax.annotate(
            f"Sep 20→21 drop\nEast {east['drop_val']:+.2f}°C\nWest {west['drop_val']:+.2f}°C",
            xy=(east["drop_dt"], east["drop_val"]),
            xytext=(-112, 18),
            textcoords="offset points",
            fontsize=8.2,
            color="#0f172a",
            arrowprops=dict(arrowstyle="->", color="#475569", lw=0.8),
            bbox=dict(boxstyle="round,pad=0.3", fc="#fef2f2", ec="#ef4444", alpha=0.95),
        )

    ax.set_title(
        "2024 Daily SST Change (ΔSST = Today − Yesterday)\n"
        "(Dots mark annual largest single-day jump and drop per sea)",
        fontsize=12,
        pad=12,
    )
    ax.set_xlabel("Date (2024)")
    ax.set_ylabel("Daily SST Change (°C/day)")
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.set_xlim(np.datetime64("2024-01-01"), np.datetime64("2024-12-31"))
    ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.6)
    ax.legend(loc="lower left", fontsize=8.5, frameon=True, facecolor="white", framealpha=0.92)
    fig.tight_layout()
    fig.savefig(OUT_DIFF_PNG, dpi=150)
    plt.close(fig)
    print("저장 완료:", OUT_DIFF_PNG)

    for st in station_data:
        print(
            f"  {st['ko']} ({st['lat']:.3f}N, {st['lon']:.3f}E): "
            f"mean={st['mean']:.2f}C, min={st['min']:.2f}C ({st['trough_date']}), "
            f"max={st['max']:.2f}C ({st['peak_date']}), "
            f">=28C={st['hot28_days']}d (streak {st['hot28_streak']}d), "
            f">=30C={st['hot30_days']}d, "
            f"jump={st['jump_val']:+.2f}C ({st['jump_date']}), "
            f"drop={st['drop_val']:+.2f}C ({st['drop_date']})"
        )

    # --- 5) HTML 리포트 생성 ---
    area_min_m = int(np.argmin(area_monthly)) + 1
    area_max_m = int(np.argmax(area_monthly)) + 1

    kpi_cards = [
        (
            "영역 연중 최저 월평균",
            f"{area_monthly[area_min_m - 1]:.1f}°C",
            f"2024년 {area_min_m}월 ({LAT_MIN:.0f}~{LAT_MAX:.0f}°N, {LON_MIN:.0f}~{LON_MAX:.0f}°E)",
        ),
        (
            "영역 연중 최고 월평균",
            f"{area_monthly[area_max_m - 1]:.1f}°C",
            f"2024년 {area_max_m}월 기준",
        ),
        (
            "영역 내 30°C↑ 관측일",
            f"{days_any_30}일",
            f"최고 {area_max_val:.2f}°C ({area_max_date})",
        ),
    ]
    for st in station_data:
        kpi_cards.append(
            (
                f"{st['ko']} 연평균 / ≥28°C",
                f"{st['mean']:.1f}°C",
                f"28°C↑ {st['hot28_days']}일 · 연교차 {st['max'] - st['min']:.1f}°C",
            )
        )

    kpi_html = "\n".join(
        f"""        <div class="card kpi">
          <div class="kpi-label">{label}</div>
          <div class="kpi-value">{value}</div>
          <div class="kpi-sub">{sub}</div>
        </div>"""
        for label, value, sub in kpi_cards
    )

    station_anomaly_rows = "\n".join(
        f"""            <tr>
              <td>{st['ko']}</td>
              <td>{st['hot28_days']}일 ({st['hot28_streak']}일 연속)</td>
              <td>{st['hot30_days']}일</td>
              <td>{st['min']:.2f}°C ({st['trough_date'][5:]})</td>
              <td>{st['max']:.2f}°C ({st['peak_date'][5:]})</td>
              <td class="pos">{st['jump_val']:+.2f}°C ({st['jump_date'][5:].replace(' → 2024-', '→')})</td>
              <td class="neg">{st['drop_val']:+.2f}°C ({st['drop_date'][5:].replace(' → 2024-', '→')})</td>
            </tr>"""
        for st in station_data
    )

    rows_html = "\n".join(
        f"""            <tr>
              <td>{m}월</td>
              <td>{area_monthly[m - 1]:.2f}</td>
              <td>{station_data[0]['monthly'][m - 1]:.2f}</td>
              <td>{station_data[1]['monthly'][m - 1]:.2f}</td>
              <td>{station_data[2]['monthly'][m - 1]:.2f}</td>
            </tr>"""
        for m in range(1, 13)
    )

    gif_exists = (OUT_DIR / GIF_NAME).exists()
    gif_note = (
        ""
        if gif_exists
        else '<p class="warn">※ 같은 폴더에 GIF 파일이 없습니다. 먼저 make_sst_gif.py를 실행하세요.</p>'
    )

    html = f"""<!DOCTYPE html>
<html lang="ko">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>2024년 한반도 주변 해수면 온도(SST) 분석</title>
  <style>
    :root {{
      --bg: #f1f5f9;
      --surface: #ffffff;
      --text: #0f172a;
      --muted: #475569;
      --border: #e2e8f0;
      --accent: #0284c7;
      --warn-bg: #fef2f2;
      --warn-border: #fecaca;
      --warn-text: #991b1b;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 28px 20px 48px;
      font-family: -apple-system, BlinkMacSystemFont, "Malgun Gothic", "Segoe UI", sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }}
    .container {{
      max-width: 1200px;
      margin: 0 auto;
    }}
    header {{
      margin-bottom: 22px;
      padding-bottom: 16px;
      border-bottom: 2px solid var(--border);
    }}
    h1 {{
      margin: 0 0 6px;
      font-size: 1.65rem;
      letter-spacing: -0.02em;
    }}
    h2 {{
      margin: 0 0 6px;
      font-size: 1.1rem;
    }}
    .meta {{
      margin: 0;
      color: var(--muted);
      font-size: 0.92rem;
    }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
      gap: 12px;
      margin-bottom: 20px;
    }}
    .card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 16px 18px;
      box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
      margin-bottom: 16px;
    }}
    .kpi-grid .card {{
      margin-bottom: 0;
    }}
    .kpi-label {{
      font-size: 0.8rem;
      color: var(--muted);
      margin-bottom: 4px;
    }}
    .kpi-value {{
      font-size: 1.4rem;
      font-weight: 700;
      color: var(--accent);
    }}
    .kpi-sub {{
      font-size: 0.76rem;
      color: var(--muted);
      margin-top: 2px;
    }}
    .anomaly-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
      gap: 12px;
      margin-top: 10px;
      margin-bottom: 12px;
    }}
    .anomaly-box {{
      background: #f8fafc;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 12px 14px;
      font-size: 0.86rem;
    }}
    .anomaly-box.highlight {{
      background: var(--warn-bg);
      border-color: var(--warn-border);
    }}
    .anomaly-title {{
      font-weight: 700;
      margin-bottom: 4px;
      font-size: 0.88rem;
    }}
    .anomaly-box.highlight .anomaly-title {{
      color: var(--warn-text);
    }}
    .viz-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(480px, 1fr));
      gap: 16px;
      margin-bottom: 16px;
    }}
    .viz-grid .card {{
      margin-bottom: 0;
    }}
    .viz-card p {{
      margin: 0 0 12px;
      font-size: 0.85rem;
      color: var(--muted);
    }}
    .viz-card img {{
      width: 100%;
      height: auto;
      display: block;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: #ffffff;
    }}
    .warn {{
      color: #b91c1c;
      font-size: 0.85rem;
    }}
    .pos {{
      color: #b91c1c;
      font-weight: 600;
    }}
    .neg {{
      color: #1d4ed8;
      font-weight: 600;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.88rem;
      margin-top: 8px;
    }}
    th, td {{
      padding: 8px 10px;
      text-align: right;
      border-bottom: 1px solid var(--border);
      white-space: nowrap;
    }}
    th:first-child, td:first-child {{
      text-align: left;
      font-weight: 600;
    }}
    th {{
      background: #f8fafc;
      color: var(--muted);
      font-weight: 600;
    }}
    tr:hover td {{
      background: #f8fafc;
    }}
    footer {{
      margin-top: 22px;
      font-size: 0.82rem;
      color: var(--muted);
      text-align: center;
    }}
  </style>
</head>
<body>
  <div class="container">
    <header style="display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; gap: 10px;">
      <div>
        <h1>2024년 한반도 주변 해수면 온도(SST) 분석</h1>
        <p class="meta">데이터: sst.day.mean.2024.nc (0.25° 일평균, 2024-01-01 ~ 2024-12-31, 총 366일) · 유효 범위: {valid_range_str} · 단위: °C</p>
      </div>
      <div style="display: flex; gap: 12px; flex-wrap: wrap;">
        <a href="sst_2024_global_interactive.html" style="color: #0284c7; text-decoration: none; font-size: 0.9rem; font-weight: 700;">전 세계 탐색기 열기 →</a>
        <a href="sst_2024_interactive.html" style="color: #0284c7; text-decoration: none; font-size: 0.9rem; font-weight: 700;">한반도 탐색기 열기 →</a>
      </div>
    </header>

    <section class="kpi-grid">
{kpi_html}
    </section>

    <section class="card">
      <h2>이상 수치 · 극값 · 데이터 품질 요약</h2>
      <p style="margin: 0; font-size: 0.85rem; color: var(--muted);">
        한반도 주변({LAT_MIN:.0f}~{LAT_MAX:.0f}°N, {LON_MIN:.0f}~{LON_MAX:.0f}°E) 영역 결측률: <strong>{area_nan_pct:.2f}%</strong> (대부분 육지) ·
        동·서·남해 대표 지점 결측: <strong>{sum(st['nan_count'] for st in station_data)}일</strong>
      </p>
      <div class="anomaly-grid">
        <div class="anomaly-box highlight">
          <div class="anomaly-title">초고수온 극값 (&gt;{EXTREME_HIGH_CELL:.0f}°C)</div>
          영역 최고 <strong>{area_max_val:.2f}°C</strong> ({area_max_date}, {area_max_lat:.3f}°N, {area_max_lon:.3f}°E)<br />
          {EXTREME_HIGH_CELL:.0f}°C 초과 격자·일수 합계: <strong>{cells_above_33}개</strong> · 30°C↑ 관측일: <strong>{days_any_30}일</strong>
        </div>
        <div class="anomaly-box">
          <div class="anomaly-title">물리적 하한 클리핑 ({FREEZE_FLOOR:.1f}°C)</div>
          영역 최저 <strong>{area_min_val:.2f}°C</strong> ({area_min_date}, {area_min_lat:.3f}°N, {area_min_lon:.3f}°E)<br />
          {FREEZE_FLOOR:.1f}°C 미만: <strong>{cells_below_freeze}개</strong> · 하한선 도달 격자·일수: <strong>{cells_at_freeze}개</strong>
        </div>
        <div class="anomaly-box highlight">
          <div class="anomaly-title">9월 20→21일 동·서해 동시 급락</div>
          동해 <strong>{east['drop_val']:+.2f}°C</strong>, 서해 <strong>{west['drop_val']:+.2f}°C</strong>로 같은 날 연중 최대 급락을 기록했습니다.
          강한 한기·기상 이벤트 유입 가능성이 높은 특이 구간입니다.
        </div>
      </div>

      <div style="overflow-x: auto;">
        <table>
          <thead>
            <tr>
              <th>해역</th>
              <th>≥28°C 일수 (최장 연속)</th>
              <th>≥30°C 일수</th>
              <th>연중 최저일</th>
              <th>연중 최고일</th>
              <th>최대 일일 급등</th>
              <th>최대 일일 급락</th>
            </tr>
          </thead>
          <tbody>
{station_anomaly_rows}
          </tbody>
        </table>
      </div>
    </section>

    <section class="viz-grid">
      <article class="card viz-card">
        <h2>월평균 SST 변화 애니메이션</h2>
        <p>한반도 주변({LAT_MIN:.0f}~{LAT_MAX:.0f}°N, {LON_MIN:.0f}~{LON_MAX:.0f}°E) 1월~12월 월평균 분포와 5°C 등온선</p>
        {gif_note}
        <img src="{GIF_NAME}" alt="2024년 한반도 주변 월평균 SST 변화 GIF" />
      </article>

      <article class="card viz-card">
        <h2>동해 · 서해 · 남해 수온 비교</h2>
        <p>해역별 대표 지점의 일별 수온(연한 선), 월평균 추이(굵은 선), 28°C 고수온 기준선</p>
        <img src="{OUT_PNG.name}" alt="2024년 동해 서해 남해 수온 비교 그래프" />
      </article>

      <article class="card viz-card">
        <h2>고수온 일수 (≥28°C) 공간 분포</h2>
        <p>영역 최장: {hot_max_val}일 ({hot_max_lat:.2f}°N, {hot_max_lon:.2f}°E) · 대표 지점 라벨은 연간 28°C 이상 일수</p>
        <img src="{OUT_HOT_PNG.name}" alt="2024년 고수온 일수 공간 분포 지도" />
      </article>

      <article class="card viz-card">
        <h2>연교차 (일별 최고 − 최저) 공간 분포</h2>
        <p>영역 최대 연교차: {range_max_val:.1f}°C ({range_max_lat:.2f}°N, {range_max_lon:.2f}°E) · 등치선 5°C 간격</p>
        <img src="{OUT_RANGE_PNG.name}" alt="2024년 연교차 공간 분포 지도" />
      </article>
    </section>

    <section class="card viz-card">
      <h2>일일 수온 변동폭 (ΔSST = 당일 − 전일) 및 급변 이벤트</h2>
      <p>각 해역의 연중 최대 급등/급락 시점을 점으로 표시했으며, 9월 20→21일 동·서해 동시 급락 구간을 강조했습니다.</p>
      <img src="{OUT_DIFF_PNG.name}" alt="2024년 일일 수온 변동폭 그래프" />
    </section>

    <section class="card viz-card">
      <h2>부산 남쪽 앞바다 (34.625°N, 129.125°E) 366일 수온 분석</h2>
      <p>25°C 이상 <strong>80일</strong> · 28°C 이상 <strong>53일</strong> · 최고 30.11°C (08-08) · 최저 13.85°C (03-05) · 최대 급등 +0.93°C (06-26→27) · 최대 급락 -1.05°C (06-22→23)</p>
      <img src="sst_2024_busan_daily.png" alt="2024년 부산 남쪽 일별 SST 그래프" />
    </section>

    <section class="card viz-card">
      <h2>겨울(2월) vs 여름(8월) 한반도 수온 히트맵 비교</h2>
      <p>2월 영역 평균 <strong>12.1°C</strong> (-1.3~23.1°C) · 8월 영역 평균 <strong>28.1°C</strong> (17.0~32.1°C) · 검은 점은 부산 남쪽(34.625°N, 129.125°E)</p>
      <img src="sst_2024_feb_vs_aug.png" alt="2024년 2월과 8월 한반도 SST 비교 히트맵" />
    </section>

    <section class="card viz-card">
      <h2>전 지구 3.8억 칸 GPU 마스크 &amp; CPU vs RTX 5060 속도 비교</h2>
      <p>전체 366×720×1,440 (379,468,800칸, 1.41 GB float32) 실측: CPU <strong>1,964 ms</strong> vs GPU 순수 연산 <strong>297 ms (6.6×)</strong> · 전송+연산 <strong>490 ms (4.0×)</strong> · 전 지구 ≥28°C 최고 비율 <strong>19.25%</strong> (2024-04-25, 바다 칸 기준 / 육지 포함 시 12.83%로 과소평가)</p>
      <img src="sst_2024_global_gpu_bench.png" alt="CPU vs RTX 5060 속도 비교 및 전 지구 28도 이상 해역 비율" />
    </section>

    <section class="card">
      <h2>권역별 박스 평균 · 간이 열파 (상위 10% 5일↑ 연속) · 9/20→21 급락 사건</h2>
      <p style="margin: 0 0 10px; font-size: 0.85rem; color: var(--muted);">
        한 지점이 아니라 동해·서해·남해 박스 전체 평균으로 계산한 추이입니다. 음영 구간은 각 해역의 연간 상위 10%(P90) 이상이 5일 이상 이어진 자체 기준 고수온 이벤트입니다.
      </p>
      <div class="viz-grid" style="margin-bottom: 14px;">
        <div class="viz-card">
          <img src="sst_2024_box_comparison.png" alt="2024년 권역별 박스 평균 SST 및 간이 열파 그래프" />
        </div>
        <div class="viz-card">
          <img src="sst_2024_sep21_drop_map.png" alt="2024년 9월 20일에서 21일 급락 공간 분포 지도" />
        </div>
      </div>
      <div style="overflow-x: auto; margin-bottom: 14px;">
        <table>
          <thead>
            <tr>
              <th>해역 (박스 범위)</th>
              <th>연평균</th>
              <th>P90 기준</th>
              <th>≥28°C 일수</th>
              <th>간이 열파 구간 (5일↑ 연속)</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>동해 (35.5~40.5°N, 129.0~134.0°E)</td>
              <td>17.87°C</td>
              <td>26.93°C</td>
              <td>11일</td>
              <td style="text-align:right;">08-04~09-02 (30일), 09-10~09-14 (5일)</td>
            </tr>
            <tr>
              <td>서해 (34.5~38.5°N, 122.0~126.5°E)</td>
              <td>16.68°C</td>
              <td>27.68°C</td>
              <td>24일</td>
              <td style="text-align:right;">08-13~09-04 (23일), 09-09~09-14 (6일)</td>
            </tr>
            <tr>
              <td>남해 (33.0~35.0°N, 126.0~130.0°E)</td>
              <td>20.74°C</td>
              <td>29.19°C</td>
              <td>56일</td>
              <td style="text-align:right;">08-04~08-29 (26일), 09-10~09-20 (11일)</td>
            </tr>
          </tbody>
        </table>
      </div>
      <h3 style="margin: 12px 0 6px; font-size: 0.98rem;">권역 박스 평균 일일 급변 TOP 10 (|ΔSST| 기준)</h3>
      <div style="overflow-x: auto;">
        <table>
          <thead>
            <tr>
              <th>순위</th>
              <th>해역</th>
              <th>날짜 변화</th>
              <th>변동폭 (ΔSST)</th>
              <th>당일 수온</th>
            </tr>
          </thead>
          <tbody>
            <tr><td>1</td><td>서해</td><td>2024-09-20 → 09-21</td><td class="neg">-1.07°C</td><td>26.95°C</td></tr>
            <tr><td>2</td><td>동해</td><td>2024-09-20 → 09-21</td><td class="neg">-0.93°C</td><td>26.25°C</td></tr>
            <tr><td>3</td><td>남해</td><td>2024-10-31 → 11-01</td><td class="neg">-0.84°C</td><td>22.75°C</td></tr>
            <tr><td>4</td><td>서해</td><td>2024-10-21 → 10-22</td><td class="neg">-0.80°C</td><td>20.44°C</td></tr>
            <tr><td>5</td><td>서해</td><td>2024-08-02 → 08-03</td><td class="pos">+0.68°C</td><td>27.15°C</td></tr>
            <tr><td>6</td><td>서해</td><td>2024-08-01 → 08-02</td><td class="pos">+0.64°C</td><td>26.47°C</td></tr>
            <tr><td>7</td><td>남해</td><td>2024-06-12 → 06-13</td><td class="pos">+0.63°C</td><td>22.15°C</td></tr>
            <tr><td>8</td><td>동해</td><td>2024-09-21 → 09-22</td><td class="neg">-0.61°C</td><td>25.64°C</td></tr>
            <tr><td>9</td><td>서해</td><td>2024-10-01 → 10-02</td><td class="neg">-0.61°C</td><td>24.22°C</td></tr>
            <tr><td>10</td><td>서해</td><td>2024-04-27 → 04-28</td><td class="pos">+0.58°C</td><td>12.59°C</td></tr>
          </tbody>
        </table>
      </div>
    </section>

    <section class="card viz-card">
      <h2>366일 전체 일별 SST 타임랩스 (Animated WebP)</h2>
      <p>월평균 12프레임 GIF 대신 2024년 1월 1일 ~ 12월 31일 매일의 변화를 약 18 FPS(20초 루프)로 재생합니다.</p>
      <img src="sst_2024_korea_daily.webp" alt="2024년 한반도 주변 366일 일별 SST 타임랩스" />
    </section>

    <section class="card">
      <h2>추출된 경량 데이터 파일 (CSV / JSON)</h2>
      <ul style="margin: 8px 0 0; padding-left: 18px; font-size: 0.9rem; line-height: 1.8;">
        <li><a href="busan_sst_2024_daily.csv" style="color: #0284c7;">busan_sst_2024_daily.csv</a> — 부산 남쪽 단일 지점 2024년 일별 수온 (15.9 KB)</li>
        <li><a href="busan_grid12x12_2024.csv" style="color: #0284c7;">busan_grid12x12_2024.csv</a> — 부산 주변 12×12 격자 × 366일 (52,704행, 1.59 MB)</li>
        <li><a href="sst_2024_global_hot28_daily.csv" style="color: #0284c7;">sst_2024_global_hot28_daily.csv</a> — 전 지구 일별 ≥28°C 바다 칸 수 및 비율(%)</li>
        <li><a href="sst_2024_global_gpu_bench.json" style="color: #0284c7;">sst_2024_global_gpu_bench.json</a> — RTX 5060 GPU 벤치마크 실측 요약</li>
        <li><a href="sst_2024_deep_analysis.json" style="color: #0284c7;">sst_2024_deep_analysis.json</a> — 권역 박스 요약, 간이 열파 구간, TOP 10 급변 이벤트</li>
      </ul>
    </section>

    <section class="card">
      <h2>월별 평균 수온 요약 (°C)</h2>
      <p style="margin: 0 0 8px; font-size: 0.84rem; color: var(--muted);">
        동해 ({station_data[0]['lat']:.2f}°N, {station_data[0]['lon']:.2f}°E) ·
        서해 ({station_data[1]['lat']:.2f}°N, {station_data[1]['lon']:.2f}°E) ·
        남해 ({station_data[2]['lat']:.2f}°N, {station_data[2]['lon']:.2f}°E)
      </p>
      <div style="overflow-x: auto;">
        <table>
          <thead>
            <tr>
              <th>월</th>
              <th>한반도 주변 평균</th>
              <th>동해</th>
              <th>서해</th>
              <th>남해</th>
            </tr>
          </thead>
          <tbody>
{rows_html}
          </tbody>
        </table>
      </div>
    </section>

    <footer>
      원본 파일: sst.day.mean.2024.nc (읽기 전용 사용) · 생성 스크립트: make_sst_gif.py, make_sst_report.py
    </footer>
  </div>
</body>
</html>
"""
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"저장 완료: {OUT_HTML} ({OUT_HTML.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
