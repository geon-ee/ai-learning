"""전 지구 GPU 벤치마크 및 고수온 비율 시각화 스크립트."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path(__file__).resolve().parent
BENCH_JSON = OUT_DIR / "sst_2024_global_gpu_bench.json"
DAILY_CSV = OUT_DIR / "sst_2024_global_hot28_daily.csv"
OUT_PNG = OUT_DIR / "sst_2024_global_gpu_bench.png"


def main() -> None:
    b = json.loads(BENCH_JSON.read_text(encoding="utf-8"))
    dates, ocean_pct, naive_pct = [], [], []
    with DAILY_CSV.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            dates.append(np.datetime64(r["date"]))
            ocean_pct.append(float(r["hot28_ocean_pct"]))
            naive_pct.append(float(r["hot28_total_grid_pct"]))

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.6, 4.8), dpi=150, gridspec_kw={"width_ratios": [1.0, 1.55]}
    )

    labels = ["CPU\n(PyTorch)", "GPU\n(Compute only)", "GPU\n(H2D + Compute)"]
    ax1.bar([0], [b["cpu_ms"]], color="#64748b", width=0.55)
    ax1.bar([1], [b["gpu_compute_ms"]], color="#16a34a", width=0.55)
    ax1.bar([2], [b["gpu_h2d_ms"]], color="#0284c7", width=0.55, label="H2D transfer")
    ax1.bar(
        [2],
        [b["gpu_compute_ms"]],
        bottom=[b["gpu_h2d_ms"]],
        color="#16a34a",
        width=0.55,
        label="GPU compute",
    )
    ax1.set_xticks([0, 1, 2])
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Elapsed Time (ms)")
    ax1.set_title(
        f"CPU vs RTX 5060 ({b['total_cells']:,} cells, {b['size_gb']:.2f} GB)",
        fontsize=11,
    )
    ax1.text(0, b["cpu_ms"] + 45, f"{b['cpu_ms']:.0f} ms", ha="center", fontweight="bold")
    ax1.text(
        1,
        b["gpu_compute_ms"] + 45,
        f"{b['gpu_compute_ms']:.0f} ms\n({b['speedup_compute']:.1f}x)",
        ha="center",
        fontweight="bold",
        color="#15803d",
    )
    ax1.text(
        2,
        b["gpu_total_ms"] + 45,
        f"{b['gpu_total_ms']:.0f} ms\n({b['speedup_total']:.1f}x)",
        ha="center",
        fontweight="bold",
        color="#0369a1",
    )
    ax1.set_ylim(0, b["cpu_ms"] * 1.24)
    ax1.grid(axis="y", linestyle=":", alpha=0.6)
    ax1.legend(loc="upper right", fontsize=8.5)

    ax2.plot(dates, ocean_pct, color="#dc2626", linewidth=1.8, label="Ocean only (~NaN denominator)")
    ax2.plot(dates, naive_pct, color="#64748b", linestyle="--", linewidth=1.4, label="Naive (incl. land/NaN)")
    pk = int(np.argmax(ocean_pct))
    ax2.scatter([dates[pk]], [ocean_pct[pk]], color="#991b1b", s=45, zorder=5)
    ax2.annotate(
        f"Peak {ocean_pct[pk]:.2f}%\n({b['peak_date']})",
        xy=(dates[pk], ocean_pct[pk]),
        xytext=(14, -22),
        textcoords="offset points",
        fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.25", fc="#fef2f2", ec="#dc2626"),
        arrowprops=dict(arrowstyle="->", color="#dc2626"),
    )
    ax2.set_title("2024 Global Ocean Share with SST ≥ 28°C", fontsize=11)
    ax2.set_ylabel("Share (%)")
    ax2.xaxis.set_major_locator(mdates.MonthLocator())
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="lower left", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=150)
    plt.close(fig)
    print(f"저장 완료: {OUT_PNG}")


if __name__ == "__main__":
    main()
