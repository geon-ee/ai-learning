"""2024년 한반도 주변 월평균 SST(해수면 온도) GIF 애니메이션 생성 스크립트.

원본 NetCDF 파일은 읽기 전용으로만 열며 수정하지 않습니다.
"""

import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import netCDF4 as nc
import numpy as np
from PIL import Image

# --- 바꿀 수 있는 설정 ---
OUT_DIR = Path(__file__).resolve().parent
DATA_DIR = OUT_DIR.parent.parent / "data" / "2026-12-21_sst_2024"
NC_PATH = DATA_DIR / "sst.day.mean.2024.nc"
OUT_GIF = OUT_DIR / "sst_2024_korea_monthly.gif"

LAT_MIN, LAT_MAX = 28.0, 46.0   # 한반도 주변 위도 범위 (°N)
LON_MIN, LON_MAX = 118.0, 138.0 # 한반도 주변 경도 범위 (°E)

VMIN, VMAX = 0.0, 32.0          # 색상 막대 최소/최대 온도 (°C)
CMAP_NAME = "RdYlBu_r"          # 색상 팔레트 (예: "RdYlBu_r", "turbo", "viridis")
FRAME_MS = 700                  # 프레임당 표시 시간 (ms, 작을수록 빠름)
DPI = 120
# ------------------------


def main() -> None:
    if not NC_PATH.exists():
        raise FileNotFoundError(f"파일을 찾을 수 없습니다: {NC_PATH}")

    with nc.Dataset(NC_PATH, mode="r") as ds:
        lat = np.asarray(ds.variables["lat"][:])
        lon = np.asarray(ds.variables["lon"][:])
        time_var = ds.variables["time"]
        dates = nc.num2date(time_var[:], time_var.units)
        months = np.array([d.month for d in dates])

        lat_idx = np.where((lat >= LAT_MIN) & (lat <= LAT_MAX))[0]
        lon_idx = np.where((lon >= LON_MIN) & (lon <= LON_MAX))[0]
        lat_sub = lat[lat_idx]
        lon_sub = lon[lon_idx]

        # 필요한 영역만 슬라이싱해서 읽기 (메모리 절약)
        sst_var = ds.variables["sst"]
        raw = sst_var[:, lat_idx, lon_idx]
        sst_sub = np.ma.filled(raw, np.nan).astype(np.float32)

    cmap = plt.get_cmap(CMAP_NAME).copy()
    cmap.set_bad(color="#d9d9d9")  # 육지(결측치) 색상

    frames: list[Image.Image] = []
    lon_grid, lat_grid = np.meshgrid(lon_sub, lat_sub)

    print("month | min(C) | mean(C) | max(C)")
    print("-" * 34)

    for m in range(1, 13):
        month_data = sst_sub[months == m]
        # 모든 날짜가 NaN인 육지 격자에서 발생하는 경고를 무시하고 평균 계산
        with np.errstate(all="ignore"):
            monthly_mean = np.nanmean(month_data, axis=0)

        m_min = float(np.nanmin(monthly_mean))
        m_mean = float(np.nanmean(monthly_mean))
        m_max = float(np.nanmax(monthly_mean))
        print(f" {m:02d}   | {m_min:6.2f} | {m_mean:7.2f} | {m_max:6.2f}")

        fig, ax = plt.subplots(figsize=(7.2, 6.0), dpi=DPI)
        mesh = ax.pcolormesh(
            lon_grid,
            lat_grid,
            monthly_mean,
            cmap=cmap,
            vmin=VMIN,
            vmax=VMAX,
            shading="auto",
        )
        # 등온선 (5°C 간격)
        contours = ax.contour(
            lon_grid,
            lat_grid,
            monthly_mean,
            levels=np.arange(0, 35, 5),
            colors="black",
            linewidths=0.45,
            alpha=0.5,
        )
        ax.clabel(contours, fmt="%d°C", fontsize=7, inline=True)

        cbar = fig.colorbar(mesh, ax=ax, pad=0.03, shrink=0.9)
        cbar.set_label("SST (°C)")

        ax.set_title(
            f"2024-{m:02d} Monthly Mean SST (Korean Peninsula)\n"
            f"Area Mean: {m_mean:.1f}°C  (Min {m_min:.1f}°C / Max {m_max:.1f}°C)",
            fontsize=11,
            pad=10,
        )
        ax.set_xlabel("Longitude (°E)")
        ax.set_ylabel("Latitude (°N)")
        ax.set_xlim(LON_MIN, LON_MAX)
        ax.set_ylim(LAT_MIN, LAT_MAX)
        ax.set_aspect(1.0 / np.cos(np.deg2rad((LAT_MIN + LAT_MAX) / 2.0)))
        ax.grid(True, linestyle=":", linewidth=0.4, color="black", alpha=0.35)

        fig.tight_layout()

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=DPI)
        plt.close(fig)
        buf.seek(0)
        # GIF 팔레트 변환 시 깔끔한 색상을 위해 RGBA -> P 변환 없이 RGB로 유지 후 저장
        frames.append(Image.open(buf).convert("RGB"))

    frames[0].save(
        OUT_GIF,
        save_all=True,
        append_images=frames[1:],
        duration=FRAME_MS,
        loop=0,
        optimize=True,
    )
    size_kb = OUT_GIF.stat().st_size / 1024
    print(f"\n저장 완료: {OUT_GIF} ({len(frames)} frames, {size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
