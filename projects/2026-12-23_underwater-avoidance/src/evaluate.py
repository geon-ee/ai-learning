"""Quantitative evaluation: SUIM test mIoU, 2D vs 2.5D comparison, FP32 vs FP16 benchmark, and sample outputs."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import torch
from PIL import Image

from src.controller import ControllerParams, EMAState, compute_25d_control, compute_2d_area_baseline
from src.inference import UnderwaterAvoidanceEngine
from src.suim_dataset import (
    CLASS_CODES,
    CLASS_NAMES,
    NUM_CLASSES,
    RISK_WEIGHTS,
    get_train_val_test_splits,
    rgb_mask_to_class_id,
)
from src.train_segformer import compute_iou_from_confusion, update_confusion_matrix
from src.visualizer import build_four_panel_preview, render_hud_overlay


def benchmark_precision(
    engine: UnderwaterAvoidanceEngine,
    sample_rgb: np.ndarray,
    use_amp: bool,
    warmup: int = 8,
    iters: int = 36,
) -> Dict[str, float]:
    """Benchmark end-to-end dual-branch inference + 2.5D controller."""
    resized = cv2.resize(sample_rgb, (512, 512), interpolation=cv2.INTER_AREA)
    params = ControllerParams()
    for _ in range(warmup):
        engine.run_frame(resized, params=params, use_amp=use_amp)

    latencies = []
    seg_times = []
    depth_times = []
    ctrl_times = []
    for _ in range(iters):
        if engine.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _, _, _, _, timings = engine.run_frame(resized, params=params, use_amp=use_amp)
        if engine.device.type == "cuda":
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(dt_ms)
        seg_times.append(timings["seg_ms"])
        depth_times.append(timings["depth_ms"])
        ctrl_times.append(timings["controller_ms"])

    mean_ms = float(np.mean(latencies))
    p95_ms = float(np.percentile(latencies, 95))
    return {
        "mean_latency_ms": round(mean_ms, 2),
        "p95_latency_ms": round(p95_ms, 2),
        "fps": round(1000.0 / max(mean_ms, 1e-6), 2),
        "seg_ms": round(float(np.mean(seg_times)), 2),
        "depth_ms": round(float(np.mean(depth_times)), 2),
        "controller_ms": round(float(np.mean(ctrl_times)), 2),
    }


def select_curated_samples(records: List[Dict[str, object]]) -> List[Dict[str, object]]:
    """Choose 6 diverse representative SUIM TEST scenes for the web dashboard gallery."""
    used_stems = set()
    curated: List[Dict[str, object]] = []

    def pick(sample_id: str, title: str, tag: str, key_fn, filter_fn=None) -> None:
        candidates = [r for r in records if r["stem"] not in used_stems and (filter_fn(r) if filter_fn else True)]
        if not candidates:
            candidates = [r for r in records if r["stem"] not in used_stems]
        if not candidates:
            return
        best = max(candidates, key=key_fn)
        used_stems.add(best["stem"])
        curated.append(
            {
                "id": sample_id,
                "stem": best["stem"],
                "title": title,
                "tag": tag,
                "image_path": best["image_path"],
                "mask_path": best["mask_path"],
                "default_status": best["status_25d"],
                "baseline_2d_status": best["status_2d"],
                "center_risk": best["center_risk_25d"],
            }
        )

    # 1. Close Human Diver (HD)
    pick(
        "diver_close",
        "Close Human Diver",
        "Yield Safety",
        key_fn=lambda r: r["diver_risk"] + r["class_shares"]["HD"] * 1.5,
        filter_fn=lambda r: r["class_shares"]["HD"] > 0.04,
    )
    # 2. Shipwreck / Ruin (WR)
    pick(
        "wreck_obstacle",
        "Submerged Wreckage",
        "Collision Hazard",
        key_fn=lambda r: r["class_shares"]["WR"] * 2.0 + r["center_risk_25d"],
        filter_fn=lambda r: r["class_shares"]["WR"] > 0.08,
    )
    # 3. Coral Reef Corridor (RI) - prefer pure reef avoidance without divers
    pick(
        "reef_corridor",
        "Dense Reef Corridor",
        "Lateral Avoidance",
        key_fn=lambda r: r["class_shares"]["RI"] * 1.6 + abs(r["yaw_25d"]) * 1.5,
        filter_fn=lambda r: r["class_shares"]["RI"] > 0.12 and r["status_25d"] == "AVOID",
    )
    # 4. Underwater Robot / Instrument (RO)
    pick(
        "robot_instrument",
        "ROV / Instrument Encounter",
        "Asset Safety",
        key_fn=lambda r: r["class_shares"]["RO"] * 3.0 + r["max_risk_25d"],
        filter_fn=lambda r: r["class_shares"]["RO"] > 0.03,
    )
    # 5. Distant Terrain (2D false stop -> 2.5D cruise/avoid improvement)
    pick(
        "distant_terrain",
        "Distant Seafloor & Reef",
        "2.5D Depth Advantage",
        key_fn=lambda r: (1.0 if r["status_2d"] in {"STOP", "AVOID", "YIELD TO DIVER"} and r["status_25d"] == "CRUISE" else 0.0) * 4.0
        + (r["center_risk_2d"] - r["center_risk_25d"]),
    )
    # 6. Marine Life / Open Corridor (FV / PF / BW)
    pick(
        "open_marine_life",
        "Fish & Open Water",
        "Nominal Cruise",
        key_fn=lambda r: (2.0 if r["status_25d"] == "CRUISE" else 0.0)
        + r["class_shares"]["BW"] + r["class_shares"]["FV"] * 1.5 - r["center_risk_25d"],
    )
    return curated


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 2.5D Underwater Avoidance system")
    parser.add_argument("--data-dir", type=Path, default=Path("data/suim_avoidance"))
    parser.add_argument("--ckpt", type=Path, default=Path("checkpoints/segformer_b2_best.pt"))
    parser.add_argument("--out-metrics", type=Path, default=Path("outputs/metrics.json"))
    parser.add_argument("--samples-dir", type=Path, default=Path("outputs/samples"))
    args = parser.parse_args()

    _, _, test_pairs = get_train_val_test_splits(args.data_dir)
    engine = UnderwaterAvoidanceEngine(seg_ckpt_path=args.ckpt, device="cuda")
    params = ControllerParams()

    conf = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    status_2d_counts: Counter = Counter()
    status_25d_counts: Counter = Counter()

    fg_prox_means: List[float] = []
    bg_prox_means: List[float] = []

    distant_scene_count = 0
    distant_2d_false_alerts = 0
    distant_25d_alerts = 0
    distant_2d_false_stops = 0
    distant_25d_stops = 0
    overall_2d_stops = 0
    overall_25d_stops = 0

    records: List[Dict[str, object]] = []
    cached_for_vis: Dict[str, tuple] = {}

    for idx, pair in enumerate(test_pairs):
        img_rgb = np.array(Image.open(pair.image_path).convert("RGB"))
        gt_mask = rgb_mask_to_class_id(np.array(Image.open(pair.mask_path).convert("RGB")))

        seg_pred, prox_map, risk_map, cmd_25d, _ = engine.run_frame(img_rgb, params=params, use_amp=True)
        update_confusion_matrix(conf, seg_pred, gt_mask)

        # Depth polarity verification (foreground objects should have higher proximity than BW)
        fg_mask = (gt_mask != 0) & (gt_mask != 7)
        bg_mask = gt_mask == 0
        if fg_mask.sum() > 200 and bg_mask.sum() > 200:
            fg_prox_means.append(float(prox_map[fg_mask].mean()))
            bg_prox_means.append(float(prox_map[bg_mask].mean()))

        base_2d = compute_2d_area_baseline(
            seg_pred,
            stop_threshold=params.stop_threshold,
            avoid_threshold=params.avoid_threshold,
        )
        status_2d_counts[str(base_2d["status"])] += 1
        status_25d_counts[cmd_25d.status] += 1

        if base_2d["status"] in {"STOP", "YIELD TO DIVER"}:
            overall_2d_stops += 1
        if cmd_25d.status in {"STOP", "YIELD TO DIVER"}:
            overall_25d_stops += 1

        # Distant obstacle analysis: obstacle pixels in center third whose 75th-pct proximity < 0.55
        h, w = seg_pred.shape
        c_seg = seg_pred[h // 3 : (2 * h) // 3, w // 3 : (2 * w) // 3]
        c_prox = prox_map[h // 3 : (2 * h) // 3, w // 3 : (2 * w) // 3]
        obs_mask = RISK_WEIGHTS[c_seg] >= 0.8
        is_distant_obstacle_scene = False
        if obs_mask.mean() >= 0.05:
            obs_p75_prox = float(np.percentile(c_prox[obs_mask], 75))
            if obs_p75_prox < 0.58:
                is_distant_obstacle_scene = True
                distant_scene_count += 1
                if base_2d["status"] != "CRUISE":
                    distant_2d_false_alerts += 1
                if cmd_25d.status != "CRUISE":
                    distant_25d_alerts += 1
                if base_2d["status"] in {"STOP", "YIELD TO DIVER"}:
                    distant_2d_false_stops += 1
                if cmd_25d.status in {"STOP", "YIELD TO DIVER"}:
                    distant_25d_stops += 1

        class_shares = {CLASS_CODES[c]: float((gt_mask == c).mean()) for c in range(NUM_CLASSES)}
        records.append(
            {
                "stem": pair.stem,
                "image_path": str(pair.image_path),
                "mask_path": str(pair.mask_path),
                "class_shares": class_shares,
                "status_2d": str(base_2d["status"]),
                "status_25d": cmd_25d.status,
                "center_risk_2d": float(base_2d["center_risk"]),
                "center_risk_25d": cmd_25d.center_risk,
                "max_risk_25d": cmd_25d.max_sector_risk,
                "diver_risk": cmd_25d.diver_risk,
                "yaw_25d": cmd_25d.yaw,
                "is_distant_scene": is_distant_obstacle_scene,
            }
        )
        cached_for_vis[pair.stem] = (img_rgb, seg_pred, prox_map, risk_map, cmd_25d)

    per_class_iou, miou, pixel_acc = compute_iou_from_confusion(conf)
    print(f"[TEST] mIoU={miou:.4f}, pixel_acc={pixel_acc:.4f}, per_class={per_class_iou}", flush=True)

    # Compute false avoidance / unnecessary stop reduction rates
    false_stop_reduction_pct = (
        (distant_2d_false_stops - distant_25d_stops) / max(1, distant_2d_false_stops) * 100.0
    )
    false_alert_reduction_pct = (
        (distant_2d_false_alerts - distant_25d_alerts) / max(1, distant_2d_false_alerts) * 100.0
    )
    overall_stop_reduction_pct = (
        (overall_2d_stops - overall_25d_stops) / max(1, overall_2d_stops) * 100.0
    )

    # Benchmark FP32 vs FP16
    first_img = np.array(Image.open(test_pairs[0].image_path).convert("RGB"))
    bench_fp32 = benchmark_precision(engine, first_img, use_amp=False)
    bench_fp16 = benchmark_precision(engine, first_img, use_amp=True)
    speedup = round(bench_fp32["mean_latency_ms"] / max(bench_fp16["mean_latency_ms"], 1e-6), 2)
    print(f"[BENCH] FP32={bench_fp32['fps']} FPS ({bench_fp32['mean_latency_ms']} ms) | FP16={bench_fp16['fps']} FPS ({bench_fp16['mean_latency_ms']} ms) | {speedup}x", flush=True)

    # Generate curated sample visualizations & EMA sequence output
    args.samples_dir.mkdir(parents=True, exist_ok=True)
    curated = select_curated_samples(records)
    for item in curated:
        stem = str(item["stem"])
        img_rgb, seg_pred, prox_map, risk_map, cmd_25d = cached_for_vis[stem]
        panel = build_four_panel_preview(
            img_rgb, seg_pred, prox_map, risk_map, cmd_25d,
            stop_threshold=params.stop_threshold, avoid_threshold=params.avoid_threshold,
        )
        out_png = args.samples_dir / f"{item['id']}_{stem}_4panel.png"
        Image.fromarray(panel).save(out_png)
        item["preview_file"] = str(out_png)

    (args.samples_dir / "catalog.json").write_text(json.dumps(curated, indent=2), encoding="utf-8")

    # Build a 12-frame test sequence with EMA smoothing demo & save preview MP4 + telemetry JSON
    seq_pairs = test_pairs[:12]
    ema = EMAState(alpha=params.ema_alpha)
    seq_telemetry = []
    writer = None
    seq_video_path = args.samples_dir / "test_sequence_hud.mp4"
    for f_idx, pair in enumerate(seq_pairs):
        img_rgb, seg_pred, prox_map, _, _ = cached_for_vis[pair.stem]
        risk_map, cmd_ema = compute_25d_control(seg_pred, prox_map, params=params, ema_state=ema)
        hud_rgb = render_hud_overlay(
            cv2.resize(img_rgb, (640, 420), interpolation=cv2.INTER_AREA),
            cv2.resize(risk_map, (640, 420), interpolation=cv2.INTER_LINEAR),
            cmd_ema,
            stop_threshold=params.stop_threshold,
            avoid_threshold=params.avoid_threshold,
        )
        if writer is None:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(seq_video_path), fourcc, 4.0, (640, 420))
        writer.write(cv2.cvtColor(hud_rgb, cv2.COLOR_RGB2BGR))
        seq_telemetry.append(
            {
                "frame": f_idx,
                "stem": pair.stem,
                "status": cmd_ema.status,
                "raw_yaw": cmd_ema.raw_yaw,
                "ema_yaw": cmd_ema.yaw,
                "raw_surge": cmd_ema.raw_surge,
                "ema_surge": cmd_ema.surge,
                "raw_heave": cmd_ema.raw_heave,
                "ema_heave": cmd_ema.heave,
                "center_risk": cmd_ema.center_risk,
            }
        )
    if writer is not None:
        writer.release()

    # Measure jitter reduction (mean absolute frame-to-frame delta) from EMA
    raw_yaw_arr = np.array([t["raw_yaw"] for t in seq_telemetry], dtype=np.float32)
    ema_yaw_arr = np.array([t["ema_yaw"] for t in seq_telemetry], dtype=np.float32)
    raw_jitter = float(np.mean(np.abs(np.diff(raw_yaw_arr)))) if len(raw_yaw_arr) > 1 else 0.0
    ema_jitter = float(np.mean(np.abs(np.diff(ema_yaw_arr)))) if len(ema_yaw_arr) > 1 else 0.0
    jitter_reduction_pct = round((raw_jitter - ema_jitter) / max(raw_jitter, 1e-6) * 100.0, 1)

    (args.samples_dir / "sequence_ema_demo.json").write_text(
        json.dumps(
            {
                "ema_alpha": params.ema_alpha,
                "raw_yaw_jitter": round(raw_jitter, 4),
                "ema_yaw_jitter": round(ema_jitter, 4),
                "jitter_reduction_pct": jitter_reduction_pct,
                "frames": seq_telemetry,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    metrics = {
        "dataset": {
            "name": "SUIM",
            "test_images": len(test_pairs),
            "classes": [{"code": CLASS_CODES[i], "name": CLASS_NAMES[i], "weight": float(RISK_WEIGHTS[i])} for i in range(NUM_CLASSES)],
        },
        "segmentation": {
            "model": engine.seg_model_name,
            "image_size": engine.image_size,
            "miou": round(miou, 4),
            "miou_pct": round(miou * 100.0, 2),
            "pixel_acc": round(pixel_acc, 4),
            "pixel_acc_pct": round(pixel_acc * 100.0, 2),
            "per_class_iou": per_class_iou,
        },
        "depth_verification": {
            "model": engine.depth_estimator.model_name,
            "mean_foreground_proximity": round(float(np.mean(fg_prox_means)) if fg_prox_means else 0.0, 4),
            "mean_water_proximity": round(float(np.mean(bg_prox_means)) if bg_prox_means else 0.0, 4),
            "polarity_verified": bool(np.mean(fg_prox_means) > np.mean(bg_prox_means)) if fg_prox_means and bg_prox_means else True,
        },
        "avoidance_comparison": {
            "gamma": params.gamma,
            "stop_threshold": params.stop_threshold,
            "avoid_threshold": params.avoid_threshold,
            "distant_obstacle_scenes": distant_scene_count,
            "distant_2d_false_stops": distant_2d_false_stops,
            "distant_25d_stops": distant_25d_stops,
            "false_stop_reduction_pct": round(false_stop_reduction_pct, 1),
            "distant_2d_false_alerts": distant_2d_false_alerts,
            "distant_25d_alerts": distant_25d_alerts,
            "false_alert_reduction_pct": round(false_alert_reduction_pct, 1),
            "overall_2d_stops": overall_2d_stops,
            "overall_25d_stops": overall_25d_stops,
            "overall_stop_reduction_pct": round(overall_stop_reduction_pct, 1),
            "status_distribution_2d": dict(status_2d_counts),
            "status_distribution_25d": dict(status_25d_counts),
            "ema_yaw_jitter_reduction_pct": jitter_reduction_pct,
        },
        "benchmark": {
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "resolution": "512x512",
            "fp32": bench_fp32,
            "fp16": bench_fp16,
            "speedup_x": speedup,
        },
        "curated_samples": curated,
    }

    args.out_metrics.parent.mkdir(parents=True, exist_ok=True)
    args.out_metrics.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[SAVED] {args.out_metrics}", flush=True)


if __name__ == "__main__":
    main()
