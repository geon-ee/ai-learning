"""2024년 한반도 주변 SST 심화 분석 및 366일 타임랩스 생성 스크립트.

원본 NetCDF 파일은 읽기 전용으로만 열며 수정하지 않습니다.

생성 파일:
  - sst_2024_box_comparison.png    : 권역별(동해·서해·남해 박스 평균) 일별/월평균 비교 + 간이 열파(상위 10% 5일↑ 연속)
  - sst_2024_sep21_drop_map.png    : 2024-09-20→21 동·서해 급락 사건의 공간 분포(ΔSST) 지도
  - sst_2024_korea_daily.webp      : 366일 전체 일별 SST 타임랩스 애니메이션 (WebP)
  - sst_2024_deep_analysis.json    : TOP 10 급변 이벤트, 간이 열파 구간, 권역 박스 요약 JSON
"""

import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import netCDF4 as nc
import numpy as np
from PIL import Image

OUT_DIR = Path(__file__).resolve().parent
DATA_DIR = OUT_DIR.parent.parent / "data" / "2026-12-21_sst_2024"
NC_PATH = DATA_DIR / "sst.day.mean.2024.nc"

OUT_BOX_PNG = OUT_DIR / "sst_2024_box_comparison.png"
OUT_DROP_PNG = OUT_DIR / "sst_2024_sep21_drop_map.png"
OUT_WEBP = OUT_DIR / "sst_2024_korea_daily.webp"
OUT_JSON = OUT_DIR / "sst_2024_deep_analysis.json"

LAT_MIN, LAT_MAX = 28.0, 46.0
LON_MIN, LON_MAX = 118.0, 138.0

# 권역 박스 정의 (이름, 영문, latMin, latMax, lonMin, lonMax, 색상)
SEA_BOXES = [
    ("동해", "East Sea Box", 35.5, 40.5, 129.0, 134.0, "#1d4ed8"),
    ("서해", "West Sea Box", 34.5, 38.5, 122.0, 126.5, "#059669"),
    ("남해", "South Sea Box", 33.0, 35.0, 126.0, 130.0, "#dc2626"),
]


def find_runs(mask: np.ndarray, date_strs: list[str], vals: np.ndarray, min_len: int = 5) -> list[dict]:
    """연속 True 구간(min_len일 이상) 추출."""
    runs = []
    start = None
    for i, flag in enumerate(mask):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            if i - start >= min_len:
                seg = vals[start:i]
                runs.append({
                    "start": date_strs[start],
                    "end": date_strs[i - 1],
                    "days": int(i - start),
                    "mean_c": round(float(np.nanmean(seg)), 2),
                    "max_c": round(float(np.nanmax(seg)), 2),
                })
            start = None
    if start is not None and len(mask) - start >= min_len:
        seg = vals[start:]
        runs.append({
            "start": date_strs[start],
            "end": date_strs[-1],
            "days": int(len(mask) - start),
            "mean_c": round(float(np.nanmean(seg)), 2),
            "max_c": round(float(np.nanmax(seg)), 2),
        })
    return runs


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

        lat_idx = np.where((lat >= LAT_MIN) & (lat <= LAT_MAX))[0]
        lon_idx = np.where((lon >= LON_MIN) & (lon <= LON_MAX))[0]
        lat_sub = lat[lat_idx]
        lon_sub = lon[lon_idx]
        area = np.ma.filled(ds.variables["sst"][:, lat_idx, lon_idx], np.nan).astype(np.float32)

    # --- 1) 권역별 박스 평균 + 간이 해양 열파(상위 10% 5일↑ 연속) + 급변 TOP 10 ---
    box_results = []
    extreme_events = []
    for ko, en, la0, la1, lo0, lo1, color in SEA_BOXES:
        rl = np.where((lat_sub >= la0) & (lat_sub <= la1))[0]
        ro = np.where((lon_sub >= lo0) & (lon_sub <= lo1))[0]
        sub = area[:, rl[:, None], ro[None, :]]
        with np.errstate(all="ignore"):
            series = np.nanmean(sub, axis=(1, 2)).astype(np.float64)

        p90 = float(np.nanpercentile(series, 90))
        hw_runs = find_runs(series >= p90, date_strs, series, min_len=5)
        diff = np.diff(series)

        # 급변 이벤트 (|ΔSST| 큰 순서)
        for i in range(len(diff)):
            if not np.isnan(diff[i]):
                extreme_events.append({
                    "sea": ko,
                    "from": date_strs[i],
                    "to": date_strs[i + 1],
                    "delta_c": round(float(diff[i]), 3),
                    "abs_delta": float(abs(diff[i])),
                    "sst_to": round(float(series[i + 1]), 2),
                })

        monthly = [float(np.nanmean(series[months == m])) for m in range(1, 13)]
        box_results.append({
            "ko": ko,
            "en": en,
            "bbox": f"{la0}~{la1}°N, {lo0}~{lo1}°E",
            "color": color,
            "mean": round(float(np.nanmean(series)), 2),
            "min": round(float(np.nanmin(series)), 2),
            "max": round(float(np.nanmax(series)), 2),
            "min_date": date_strs[int(np.nanargmin(series))],
            "max_date": date_strs[int(np.nanargmax(series))],
            "p90": round(p90, 2),
            "heatwaves": hw_runs,
            "series": series,
            "monthly": monthly,
            "days_ge28": int(np.sum(series >= 28.0)),
        })

    # TOP 10 급변 이벤트 (절대값 기준)
    extreme_events.sort(key=lambda x: x["abs_delta"], reverse=True)
    top10_events = [
        {k: v for k, v in ev.items() if k != "abs_delta"}
        for ev in extreme_events[:10]
    ]

    # --- 1-A) 권역 박스 평균 비교 + 상위 10% 간이 열파 시각화 ---
    fig, ax = plt.subplots(figsize=(10.0, 5.2), dpi=150)
    monthly_dates = np.array([np.datetime64(f"2024-{m:02d}-15") for m in range(1, 13)])
    for b in box_results:
        ax.plot(dates, b["series"], color=b["color"], linewidth=1.2, alpha=0.85,
                label=f"{b['en']} (mean {b['mean']:.1f}°C | P90={b['p90']:.1f}°C | ≥28°C: {b['days_ge28']}d)")
        ax.plot(monthly_dates, b["monthly"], color=b["color"], linewidth=2.0, linestyle=":", marker="o", markersize=3.5, alpha=0.65)
        for hw in b["heatwaves"]:
            d0, d1 = np.datetime64(hw["start"]), np.datetime64(hw["end"])
            mask = (dates >= d0) & (dates <= d1)
            ax.fill_between(dates, b["p90"], b["series"], where=mask, color=b["color"], alpha=0.18)

    ax.axhline(28.0, color="#f97316", linestyle="--", linewidth=1.0, alpha=0.75, label="28°C threshold")
    ax.set_title(
        "2024 Regional Box-Mean SST: East / West / South Sea\n"
        "(Shaded regions = self-baseline extreme warmth: ≥ 90th percentile for 5+ consecutive days)",
        fontsize=11.5,
        pad=10,
    )
    ax.set_xlabel("Date (2024)")
    ax.set_ylabel("Box-Mean SST (°C)")
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.set_xlim(np.datetime64("2024-01-01"), np.datetime64("2024-12-31"))
    ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.6)
    ax.legend(loc="upper left", fontsize=8.3, frameon=True, facecolor="white", framealpha=0.92)
    fig.tight_layout()
    fig.savefig(OUT_BOX_PNG, dpi=150)
    plt.close(fig)
    print("저장 완료:", OUT_BOX_PNG)

    # --- 2) 2024-09-20 → 09-21 급락 사건 공간 분포(ΔSST) 지도 ---
    idx_sep21 = date_strs.index("2024-09-21")
    drop_map = area[idx_sep21] - area[idx_sep21 - 1]
    cmap_div = plt.get_cmap("RdBu_r").copy()
    cmap_div.set_bad(color="#d9d9d9")
    lon_grid, lat_grid = np.meshgrid(lon_sub, lat_sub)
    aspect = 1.0 / np.cos(np.deg2rad((LAT_MIN + LAT_MAX) / 2.0))

    min_drop_idx = np.unravel_index(np.nanargmin(drop_map), drop_map.shape)
    max_rise_idx = np.unravel_index(np.nanargmax(drop_map), drop_map.shape)
    min_drop_val = float(drop_map[min_drop_idx])
    max_rise_val = float(drop_map[max_rise_idx])

    fig, ax = plt.subplots(figsize=(7.6, 6.2), dpi=150)
    mesh = ax.pcolormesh(lon_grid, lat_grid, drop_map, cmap=cmap_div, vmin=-2.5, vmax=2.5, shading="auto")
    cbar = fig.colorbar(mesh, ax=ax, pad=0.03, shrink=0.9)
    cbar.set_label("ΔSST (2024-09-21 minus 2024-09-20, °C)")

    # 최심 급락 지점 표시
    ax.scatter(
        [lon_sub[min_drop_idx[1]]], [lat_sub[min_drop_idx[0]]],
        s=90, color="#1e3a8a", edgecolor="white", linewidth=1.4, zorder=5,
    )
    ax.annotate(
        f"Max drop {min_drop_val:+.2f}°C\n({lat_sub[min_drop_idx[0]]:.2f}°N, {lon_sub[min_drop_idx[1]]:.2f}°E)",
        xy=(lon_sub[min_drop_idx[1]], lat_sub[min_drop_idx[0]]),
        xytext=(-130, 14),
        textcoords="offset points",
        fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.25", fc="#eff6ff", ec="#1d4ed8", alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=0.9),
    )

    ax.set_title(
        "Single-Day Cooling Event: 2024-09-20 → 09-21 (ΔSST)\n"
        f"Area Mean: {float(np.nanmean(drop_map)):+.2f}°C  |  Max Drop: {min_drop_val:+.2f}°C  |  Max Rise: {max_rise_val:+.2f}°C",
        fontsize=11,
        pad=10,
    )
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_xlim(LON_MIN, LON_MAX)
    ax.set_ylim(LAT_MIN, LAT_MAX)
    ax.set_aspect(aspect)
    ax.grid(True, linestyle=":", linewidth=0.45, color="black", alpha=0.35)
    fig.tight_layout()
    fig.savefig(OUT_DROP_PNG, dpi=150)
    plt.close(fig)
    print(f"저장 완료: {OUT_DROP_PNG} (최대 급락 {min_drop_val:+.2f}°C at {lat_sub[min_drop_idx[0]]:.2f}N, {lon_sub[min_drop_idx[1]]:.2f}E)")

    # --- 3) 366일 전체 일별 타임랩스 (24비트 Animated WebP, 고속 렌더링) ---
    print("366일 타임랩스 WebP 생성 중...")
    cmap = plt.get_cmap("RdYlBu_r").copy()
    cmap.set_bad(color="#d9d9d9")

    # 빠른 프레임 생성: figure 재사용 + image data만 교체
    fig, ax = plt.subplots(figsize=(5.6, 4.8), dpi=90)
    mesh = ax.pcolormesh(lon_grid, lat_grid, area[0], cmap=cmap, vmin=0.0, vmax=32.0, shading="auto")
    cbar = fig.colorbar(mesh, ax=ax, pad=0.03, shrink=0.9)
    cbar.set_label("SST (°C)", fontsize=9)
    title_obj = ax.set_title("", fontsize=10.5, pad=8)
    ax.set_xlabel("Longitude (°E)", fontsize=9)
    ax.set_ylabel("Latitude (°N)", fontsize=9)
    ax.set_xlim(LON_MIN, LON_MAX)
    ax.set_ylim(LAT_MIN, LAT_MAX)
    ax.set_aspect(aspect)
    ax.grid(True, linestyle=":", linewidth=0.4, color="black", alpha=0.3)
    fig.tight_layout()

    # 2일 간격 183프레임이면 용량/속도/부드러움 최적 (약 11초 루프, 16 FPS)
    # 366일 전체를 그대로 담되 18 FPS(약 20초 루프)로 저장!
    frames: list[Image.Image] = []
    for t in range(len(date_strs)):
        # pcolormesh shading='auto' with set_array accepts raveled C-order
        mesh.set_array(area[t].ravel())
        m_val = float(np.nanmean(area[t]))
        title_obj.set_text(f"{date_strs[t]}  Daily SST  (Area Mean: {m_val:.1f}°C)")
        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        frames.append(Image.fromarray(rgba[:, :, :3].copy(), mode="RGB"))
    plt.close(fig)

    frames[0].save(
        OUT_WEBP,
        save_all=True,
        append_images=frames[1:],
        duration=55,   # ~18 fps → 366일 약 20초
        loop=0,
        quality=72,
        method=2,
    )
    print(f"저장 완료: {OUT_WEBP} ({len(frames)} frames, {OUT_WEBP.stat().st_size / (1024 * 1024):.2f} MB)")

    # --- 4) JSON 요약 저장 ---
    summary = {
        "boxes": [
            {
                "ko": b["ko"],
                "bbox": b["bbox"],
                "mean": b["mean"],
                "min": b["min"],
                "max": b["max"],
                "min_date": b["min_date"],
                "max_date": b["max_date"],
                "p90": b["p90"],
                "days_ge28": b["days_ge28"],
                "heatwaves": b["heatwaves"],
            }
            for b in box_results
        ],
        "top10_daily_changes": top10_events,
        "sep21_event": {
            "area_mean_delta": round(float(np.nanmean(drop_map)), 2),
            "max_drop_c": round(min_drop_val, 2),
            "max_drop_lat": round(float(lat_sub[min_drop_idx[0]]), 3),
            "max_drop_lon": round(float(lon_sub[min_drop_idx[1]]), 3),
            "max_rise_c": round(max_rise_val, 2),
        },
        "timelapse_file": OUT_WEBP.name,
        "timelapse_frames": len(frames),
    }
    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"저장 완료: {OUT_JSON}")

    print("\n[권역 박스 평균 요약]")
    for b in summary["boxes"]:
        print(f"  {b['ko']} ({b['bbox']}): mean={b['mean']}C, P90={b['p90']}C, >=28C={b['days_ge28']}일, 간이열파={len(b['heatwaves'])}회")
    print("\n[|ΔSST| 급변 TOP 5]")
    for ev in top10_events[:5]:
        print(f"  {ev['sea']} {ev['from']}→{ev['to']}: {ev['delta_c']:+.2f}°C (당일 {ev['sst_to']}°C)")


if __name__ == "__main__":
    main()
