"""부산 남쪽(34.625°N, 129.125°E) 1년치 분석, 2월 vs 8월 비교 히트맵, 경량 CSV 추출기.

원본 NetCDF 파일은 읽기 전용으로만 열며 수정하지 않습니다.

생성 파일:
  - sst_2024_busan_daily.png      : 부산 남쪽 한 칸(34.625°N, 129.125°E) 366일 시계열 (25°C, 28°C 기준선)
  - sst_2024_feb_vs_aug.png       : 한반도 주변 2월 vs 8월 월평균 SST 나란히 비교
  - busan_sst_2024_daily.csv      : 부산 남쪽 한 칸의 2024년 일별 CSV (경량)
  - busan_grid12x12_2024.csv      : 부산 주변 12×12 격자 × 366일 CSV (브라우저/Git 공유용)
"""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import netCDF4 as nc
import numpy as np

OUT_DIR = Path(__file__).resolve().parent
DATA_DIR = OUT_DIR.parent.parent / "data" / "2026-12-21_sst_2024"
NC_PATH = DATA_DIR / "sst.day.mean.2024.nc"

OUT_BUSAN_PNG = OUT_DIR / "sst_2024_busan_daily.png"
OUT_FEB_AUG_PNG = OUT_DIR / "sst_2024_feb_vs_aug.png"
OUT_BUSAN_CSV = OUT_DIR / "busan_sst_2024_daily.csv"
OUT_GRID_CSV = OUT_DIR / "busan_grid12x12_2024.csv"

# 부산 남쪽 대표 지점
BUSAN_LAT = 34.625
BUSAN_LON = 129.125

# 한반도 주변 범위 (2월 vs 8월 비교)
LAT_MIN, LAT_MAX = 28.0, 46.0
LON_MIN, LON_MAX = 118.0, 138.0


def nearest_index(arr: np.ndarray, target: float) -> int:
    return int(np.argmin(np.abs(arr - target)))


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

        # --- 1) 부산 남쪽 한 칸 (34.625°N, 129.125°E) 366일 분석 ---
        i_lat = nearest_index(lat, BUSAN_LAT)
        i_lon = nearest_index(lon, BUSAN_LON)
        actual_lat = float(lat[i_lat])
        actual_lon = float(lon[i_lon])
        busan = np.ma.filled(sst_var[:, i_lat, i_lon], np.nan).astype(np.float64)

        days_25 = int(np.sum(busan >= 25.0))
        days_28 = int(np.sum(busan >= 28.0))
        i_max = int(np.nanargmax(busan))
        i_min = int(np.nanargmin(busan))
        diff = np.diff(busan)
        i_jump = int(np.nanargmax(diff))
        i_drop = int(np.nanargmin(diff))

        fig, ax = plt.subplots(figsize=(9.6, 5.0), dpi=150)
        ax.plot(dates, busan, color="#0284c7", linewidth=1.6, label=f"Busan South ({actual_lat:.3f}°N, {actual_lon:.3f}°E)")
        ax.axhline(25.0, color="#f59e0b", linestyle="--", linewidth=1.1, label=f"25°C threshold ({days_25} days ≥25°C)")
        ax.axhline(28.0, color="#dc2626", linestyle="--", linewidth=1.1, label=f"28°C threshold ({days_28} days ≥28°C)")

        ax.fill_between(dates, 25.0, busan, where=(busan >= 25.0), color="#fde68a", alpha=0.4)
        ax.fill_between(dates, 28.0, busan, where=(busan >= 28.0), color="#fca5a5", alpha=0.5)

        ax.scatter([dates[i_max]], [busan[i_max]], color="#b91c1c", s=50, zorder=5)
        ax.annotate(
            f"Peak {busan[i_max]:.2f}°C\n({date_strs[i_max]})",
            xy=(dates[i_max], busan[i_max]),
            xytext=(-78, -28),
            textcoords="offset points",
            fontsize=8.2,
            bbox=dict(boxstyle="round,pad=0.25", fc="#fef2f2", ec="#dc2626"),
            arrowprops=dict(arrowstyle="->", color="#dc2626", lw=0.8),
        )
        ax.scatter([dates[i_min]], [busan[i_min]], color="#1d4ed8", s=50, zorder=5)
        ax.annotate(
            f"Min {busan[i_min]:.2f}°C\n({date_strs[i_min]})",
            xy=(dates[i_min], busan[i_min]),
            xytext=(12, 12),
            textcoords="offset points",
            fontsize=8.2,
            bbox=dict(boxstyle="round,pad=0.25", fc="#eff6ff", ec="#1d4ed8"),
            arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=0.8),
        )

        ax.set_title(
            f"2024 Daily SST at Busan South ({actual_lat:.3f}°N, {actual_lon:.3f}°E)\n"
            f"Max Jump: {diff[i_jump]:+.2f}°C ({date_strs[i_jump]}→{date_strs[i_jump+1][5:]})  |  "
            f"Max Drop: {diff[i_drop]:+.2f}°C ({date_strs[i_drop]}→{date_strs[i_drop+1][5:]})",
            fontsize=11.5,
            pad=10,
        )
        ax.set_xlabel("Date (2024)")
        ax.set_ylabel("SST (°C)")
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        ax.set_xlim(np.datetime64("2024-01-01"), np.datetime64("2024-12-31"))
        ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.6)
        ax.legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="white", framealpha=0.92)
        fig.tight_layout()
        fig.savefig(OUT_BUSAN_PNG, dpi=150)
        plt.close(fig)

        # 부산 단일 지점 경량 CSV
        with OUT_BUSAN_CSV.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["date", "lat", "lon", "sst_c", "delta_c", "ge_25", "ge_28"])
            for t in range(len(date_strs)):
                v = busan[t]
                d = "" if t == 0 or np.isnan(v) or np.isnan(busan[t - 1]) else f"{v - busan[t - 1]:.3f}"
                w.writerow([
                    date_strs[t],
                    f"{actual_lat:.3f}",
                    f"{actual_lon:.3f}",
                    "" if np.isnan(v) else f"{v:.3f}",
                    d,
                    int(v >= 25.0) if not np.isnan(v) else "",
                    int(v >= 28.0) if not np.isnan(v) else "",
                ])

        # 부산 주변 12×12 격자 경량 CSV 추출
        lat_start = max(0, i_lat - 5)
        lat_end = min(len(lat), lat_start + 12)
        lon_start = max(0, i_lon - 5)
        lon_end = min(len(lon), lon_start + 12)
        grid_sub = np.ma.filled(sst_var[:, lat_start:lat_end, lon_start:lon_end], np.nan).astype(np.float32)
        with OUT_GRID_CSV.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["date", "lat", "lon", "sst_c"])
            for t, d_str in enumerate(date_strs):
                for r_idx, la in enumerate(lat[lat_start:lat_end]):
                    for c_idx, lo in enumerate(lon[lon_start:lon_end]):
                        val = grid_sub[t, r_idx, c_idx]
                        w.writerow([d_str, f"{float(la):.3f}", f"{float(lo):.3f}", "" if np.isnan(val) else f"{float(val):.2f}"])

        # --- 2) 한반도 주변 2월 vs 8월 히트맵 나란히 비교 ---
        lat_idx = np.where((lat >= LAT_MIN) & (lat <= LAT_MAX))[0]
        lon_idx = np.where((lon >= LON_MIN) & (lon <= LON_MAX))[0]
        lat_sub = lat[lat_idx]
        lon_sub = lon[lon_idx]
        area_sub = np.ma.filled(sst_var[:, lat_idx, lon_idx], np.nan).astype(np.float32)

        with np.errstate(all="ignore"):
            feb_mean = np.nanmean(area_sub[months == 2], axis=0)
            aug_mean = np.nanmean(area_sub[months == 8], axis=0)

        cmap = plt.get_cmap("RdYlBu_r").copy()
        cmap.set_bad(color="#d9d9d9")
        lon_grid, lat_grid = np.meshgrid(lon_sub, lat_sub)
        aspect = 1.0 / np.cos(np.deg2rad((LAT_MIN + LAT_MAX) / 2.0))

        fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.8), dpi=150, sharey=True)
        for ax, data, title in [
            (axes[0], feb_mean, f"2024 Feb Mean SST\n(Mean {np.nanmean(feb_mean):.1f}°C | {np.nanmin(feb_mean):.1f}–{np.nanmax(feb_mean):.1f}°C)"),
            (axes[1], aug_mean, f"2024 Aug Mean SST\n(Mean {np.nanmean(aug_mean):.1f}°C | {np.nanmin(aug_mean):.1f}–{np.nanmax(aug_mean):.1f}°C)"),
        ]:
            mesh = ax.pcolormesh(lon_grid, lat_grid, data, cmap=cmap, vmin=0.0, vmax=32.0, shading="auto")
            cs = ax.contour(lon_grid, lat_grid, data, levels=np.arange(0, 35, 5), colors="black", linewidths=0.45, alpha=0.5)
            ax.clabel(cs, fmt="%d°C", fontsize=7, inline=True)
            ax.scatter([actual_lon], [actual_lat], s=42, color="black", edgecolor="white", linewidth=1.0, zorder=5)
            ax.set_title(title, fontsize=11.5, pad=8)
            ax.set_xlabel("Longitude (°E)")
            ax.set_xlim(LON_MIN, LON_MAX)
            ax.set_ylim(LAT_MIN, LAT_MAX)
            ax.set_aspect(aspect)
            ax.grid(True, linestyle=":", linewidth=0.4, color="black", alpha=0.35)

        axes[0].set_ylabel("Latitude (°N)")
        cbar = fig.colorbar(mesh, ax=axes, pad=0.02, shrink=0.9)
        cbar.set_label("Monthly Mean SST (°C)")
        fig.suptitle("Korean Peninsula SST: Winter (Feb) vs Summer (Aug) 2024", fontsize=13, y=0.98)
        fig.savefig(OUT_FEB_AUG_PNG, dpi=150, bbox_inches="tight")
        plt.close(fig)

    print(f"저장 완료: {OUT_BUSAN_PNG}")
    print(f"  부산 남쪽 ({actual_lat:.3f}N, {actual_lon:.3f}E): >=25C={days_25}일, >=28C={days_28}일, "
          f"최고={busan[i_max]:.2f}C ({date_strs[i_max]}), 최저={busan[i_min]:.2f}C ({date_strs[i_min]}), "
          f"최대급등={diff[i_jump]:+.2f}C ({date_strs[i_jump]}→{date_strs[i_jump+1]}), "
          f"최대급락={diff[i_drop]:+.2f}C ({date_strs[i_drop]}→{date_strs[i_drop+1]})")
    print(f"저장 완료: {OUT_FEB_AUG_PNG}")
    print(f"저장 완료: {OUT_BUSAN_CSV} ({OUT_BUSAN_CSV.stat().st_size / 1024:.1f} KB)")
    print(f"저장 완료: {OUT_GRID_CSV} ({OUT_GRID_CSV.stat().st_size / 1024:.1f} KB, 12x12x366 = {12*12*len(date_strs):,}행)")


if __name__ == "__main__":
    main()
