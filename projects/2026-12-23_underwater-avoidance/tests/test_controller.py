"""Unit tests for the 2.5D Underwater Obstacle Avoidance & Virtual Steering Controller."""

from __future__ import annotations

import numpy as np

from src.controller import (
    ControllerParams,
    EMAState,
    compute_25d_control,
    compute_2d_area_baseline,
    compute_pixel_risk_map,
)


def test_distant_obstacle_suppressed_by_25d_vs_2d() -> None:
    """Distant reef in center should trigger 2D STOP/AVOID but 2.5D CRUISE."""
    h, w = 240, 320
    seg = np.zeros((h, w), dtype=np.uint8)
    # Place reef (class 5, W=0.8) across center third
    seg[80:160, 100:220] = 5
    # Distant proximity C = 0.25 -> with gamma=2.0, R = 0.8 * 0.0625 = 0.05
    prox = np.full((h, w), 0.25, dtype=np.float32)

    base_2d = compute_2d_area_baseline(seg, stop_threshold=0.55)
    _, cmd_25d = compute_25d_control(seg, prox, params=ControllerParams(gamma=2.0, stop_threshold=0.55))

    assert base_2d["status"] == "STOP"
    assert cmd_25d.status == "CRUISE"
    assert cmd_25d.center_risk < 0.1


def test_close_diver_triggers_yield_to_diver() -> None:
    """Close human diver (class 1, W=1.0) in center band must trigger YIELD TO DIVER."""
    h, w = 240, 320
    seg = np.zeros((h, w), dtype=np.uint8)
    seg[70:170, 110:210] = 1  # HD
    prox = np.full((h, w), 0.88, dtype=np.float32)

    _, cmd = compute_25d_control(seg, prox, params=ControllerParams(gamma=2.0, stop_threshold=0.55))
    assert cmd.status == "YIELD TO DIVER"
    assert cmd.surge == 0.0
    assert cmd.diver_risk > 0.7


def test_lateral_obstacle_steers_away_and_marine_snow_filtered() -> None:
    """Obstacle on left triggers positive yaw (steer right); isolated specks are denoised."""
    h, w = 240, 320
    seg = np.zeros((h, w), dtype=np.uint8)
    prox = np.full((h, w), 0.1, dtype=np.float32)
    # Left-side close wreck (class 3, W=0.8)
    seg[60:180, 10:90] = 3
    prox[60:180, 10:90] = 0.85

    # Inject single-pixel marine snow specks on right side
    seg[100, 260] = 4
    prox[100, 260] = 1.0

    risk_map, cmd = compute_25d_control(seg, prox, params=ControllerParams(gamma=2.0))
    assert risk_map[100, 260] < 0.05, "Isolated marine snow pixel should be removed by morphological filter"
    assert cmd.yaw > 0.15, f"Expected positive yaw (steer right) when left is blocked, got {cmd.yaw}"


def test_ema_reduces_yaw_jitter() -> None:
    """EMA filter should smooth oscillating raw yaw commands."""
    ema = EMAState(alpha=0.35)
    raw_seq = [0.6, -0.5, 0.55, -0.45, 0.5, -0.4]
    out_seq = [ema.update(0.5, y, 0.0)[1] for y in raw_seq]

    raw_jitter = float(np.mean(np.abs(np.diff(raw_seq))))
    ema_jitter = float(np.mean(np.abs(np.diff(out_seq))))
    assert ema_jitter < raw_jitter * 0.6
