"""전 지구 3.8억 칸(366×720×1440) SST GPU 마스크 및 CPU vs GPU 속도 비교 스크립트.

C:\\ocean-ai\\.venv에는 PyTorch+CUDA가 있고 netCDF4가 없으므로,
시스템 Python으로 뽑은 임시 .npy 파일을 읽어 RTX 5060 GPU에서 실측합니다.
"""

import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

OUT_DIR = Path(__file__).resolve().parent
NPY_PATH = Path(r"C:\Users\User\.gemini\antigravity-cli\brain\77271d9d-4a52-4673-a9fb-9edacf4c899f\scratch\sst_global_2024.npy")
DATES_PATH = Path(r"C:\Users\User\.gemini\antigravity-cli\brain\77271d9d-4a52-4673-a9fb-9edacf4c899f\scratch\sst_global_2024_dates.json")
OUT_CSV = OUT_DIR / "sst_2024_global_hot28_daily.csv"
OUT_JSON = OUT_DIR / "sst_2024_global_gpu_bench.json"

THRESHOLD = 28.0


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU를 찾을 수 없습니다.")

    device_name = torch.cuda.get_device_name(0)
    print(f"GPU: {device_name} | PyTorch: {torch.__version__}")

    sst_np = np.load(NPY_PATH)
    dates = json.loads(DATES_PATH.read_text(encoding="utf-8"))
    n_cells = int(sst_np.size)
    size_gb = sst_np.nbytes / (1024 ** 3)
    print(f"Shape: {sst_np.shape} ({n_cells:,} cells, {size_gb:.2f} GB float32)")

    sst_cpu = torch.from_numpy(sst_np)

    # --- 1) CPU 연산 시간 측정 ---
    t0 = time.perf_counter()
    ocean_cpu = ~torch.isnan(sst_cpu)
    hot_cpu = sst_cpu >= THRESHOLD
    ocean_cnt_cpu = ocean_cpu.sum(dim=(1, 2))
    hot_cnt_cpu = hot_cpu.sum(dim=(1, 2))
    ratio_cpu = (hot_cnt_cpu.to(torch.float32) / ocean_cnt_cpu.to(torch.float32)) * 100.0
    cpu_sec = time.perf_counter() - t0
    print(f"[CPU] 전체 마스크 + 합산 + 비율: {cpu_sec * 1000:.1f} ms")

    # --- 2) GPU 전송 포함 시간 측정 ---
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    sst_gpu = sst_cpu.to("cuda")
    torch.cuda.synchronize()
    h2d_sec = time.perf_counter() - t1

    # 워밍업 1회
    _ = (~torch.isnan(sst_gpu)).sum(dim=(1, 2))
    torch.cuda.synchronize()

    # --- 3) GPU 순수 연산 시간 측정 (3회 평균) ---
    gpu_runs = []
    for _ in range(3):
        torch.cuda.synchronize()
        ts = time.perf_counter()
        ocean_gpu = ~torch.isnan(sst_gpu)
        hot_gpu = sst_gpu >= THRESHOLD
        ocean_cnt_gpu = ocean_gpu.sum(dim=(1, 2))
        hot_cnt_gpu = hot_gpu.sum(dim=(1, 2))
        ratio_gpu = (hot_cnt_gpu.to(torch.float32) / ocean_cnt_gpu.to(torch.float32)) * 100.0
        torch.cuda.synchronize()
        gpu_runs.append(time.perf_counter() - ts)

    gpu_compute_sec = float(np.mean(gpu_runs))
    gpu_total_sec = h2d_sec + gpu_compute_sec

    ocean_cnt = ocean_cnt_gpu.cpu().numpy()
    hot_cnt = hot_cnt_gpu.cpu().numpy()
    ratio_pct = ratio_gpu.cpu().numpy()

    # CPU/GPU 결과 일치 검증
    diff_max = float(np.max(np.abs(ratio_pct - ratio_cpu.numpy())))
    peak_idx = int(np.argmax(ratio_pct))
    min_idx = int(np.argmin(ratio_pct))

    # NaN을 0%로 잘못 나눴을 때와의 비교 (전체 격자 분모 vs 실제 바다 분모)
    total_grid_per_day = sst_np.shape[1] * sst_np.shape[2]
    naive_peak_pct = float(hot_cnt[peak_idx] / total_grid_per_day * 100.0)

    print(f"[GPU H2D 전송] {h2d_sec * 1000:.1f} ms")
    print(f"[GPU 순수 연산] {gpu_compute_sec * 1000:.1f} ms (CPU 대비 {cpu_sec / gpu_compute_sec:.1f}x 빠름)")
    print(f"[GPU 전송+연산] {gpu_total_sec * 1000:.1f} ms (CPU 대비 {cpu_sec / gpu_total_sec:.1f}x 빠름)")
    print(f"[검증] CPU vs GPU 최대 오차: {diff_max:.6f}%")
    print(f"[전 지구 ≥28°C 비율] 최고: {ratio_pct[peak_idx]:.2f}% ({dates[peak_idx]}, {int(hot_cnt[peak_idx]):,} / {int(ocean_cnt[peak_idx]):,} 바다 칸)")
    print(f"  ※ 전체 격자(육지 포함)로 잘못 나누면 최고일이 {naive_peak_pct:.2f}%로 과소평가됨!")
    print(f"[전 지구 ≥28°C 비율] 최저: {ratio_pct[min_idx]:.2f}% ({dates[min_idx]})")

    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["date", "ocean_cells", "hot28_cells", "hot28_ocean_pct", "hot28_total_grid_pct"])
        for t, d in enumerate(dates):
            w.writerow([
                d,
                int(ocean_cnt[t]),
                int(hot_cnt[t]),
                f"{float(ratio_pct[t]):.4f}",
                f"{float(hot_cnt[t] / total_grid_per_day * 100.0):.4f}",
            ])

    summary = {
        "device": device_name,
        "torch": torch.__version__,
        "shape": list(sst_np.shape),
        "total_cells": n_cells,
        "size_gb": round(size_gb, 3),
        "threshold_c": THRESHOLD,
        "cpu_ms": round(cpu_sec * 1000, 2),
        "gpu_h2d_ms": round(h2d_sec * 1000, 2),
        "gpu_compute_ms": round(gpu_compute_sec * 1000, 2),
        "gpu_total_ms": round(gpu_total_sec * 1000, 2),
        "speedup_compute": round(cpu_sec / gpu_compute_sec, 2),
        "speedup_total": round(cpu_sec / gpu_total_sec, 2),
        "peak_date": dates[peak_idx],
        "peak_ocean_pct": round(float(ratio_pct[peak_idx]), 3),
        "peak_naive_pct": round(naive_peak_pct, 3),
        "min_date": dates[min_idx],
        "min_ocean_pct": round(float(ratio_pct[min_idx]), 3),
        "cpu_gpu_max_diff_pct": round(diff_max, 6),
    }
    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"저장 완료: {OUT_CSV}")
    print(f"저장 완료: {OUT_JSON}")


if __name__ == "__main__":
    main()
