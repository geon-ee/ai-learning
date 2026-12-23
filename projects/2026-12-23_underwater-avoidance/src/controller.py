"""2.5D Underwater Obstacle Avoidance & Virtual Steering Controller."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.suim_dataset import CLASS_CODES, RISK_WEIGHTS


@dataclass
class ControllerParams:
    gamma: float = 2.0
    stop_threshold: float = 0.55
    avoid_threshold: float = 0.28
    reverse_threshold: float = 0.78
    k_p: float = 1.65
    k_z: float = 1.35
    ema_alpha: float = 0.35
    denoise_ksize: int = 5
    percentile: float = 95.0


@dataclass
class ControlCommand:
    status: str  # CRUISE | AVOID | STOP | REVERSE | YIELD TO DIVER
    surge: float  # [-0.5, 1.0] forward speed (+ forward, 0 stop, - reverse)
    yaw: float  # [-1.0, 1.0] (+ steer right, - steer left)
    heave: float  # [-1.0, 1.0] (+ ascend up, - descend down)
    raw_surge: float
    raw_yaw: float
    raw_heave: float
    center_risk: float
    max_sector_risk: float
    diver_risk: float
    sector_grid: List[List[float]]  # 3x3
    left_risk: float
    right_risk: float
    top_risk: float
    bottom_risk: float
    dominant_hazard_class: str
    advisory: str

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


class EMAState:
    """Exponential Moving Average filter for continuous video/sequence control commands."""

    def __init__(self, alpha: float = 0.35) -> None:
        self.alpha = float(np.clip(alpha, 0.05, 1.0))
        self.surge: Optional[float] = None
        self.yaw: Optional[float] = None
        self.heave: Optional[float] = None

    def reset(self) -> None:
        self.surge = None
        self.yaw = None
        self.heave = None

    def update(self, surge: float, yaw: float, heave: float, alpha: Optional[float] = None) -> Tuple[float, float, float]:
        a = float(np.clip(alpha if alpha is not None else self.alpha, 0.05, 1.0))
        if self.surge is None:
            self.surge, self.yaw, self.heave = surge, yaw, heave
        else:
            self.surge = a * surge + (1.0 - a) * self.surge
            self.yaw = a * yaw + (1.0 - a) * self.yaw
            self.heave = a * heave + (1.0 - a) * self.heave
        return float(self.surge), float(self.yaw), float(self.heave)


def compute_pixel_risk_map(
    seg_class_map: np.ndarray,
    proximity_map: np.ndarray,
    gamma: float = 2.0,
    denoise_ksize: int = 5,
) -> np.ndarray:
    """Fuse semantic risk weights W(class) and proximity C(x, y)^gamma with marine-snow filtering."""
    weight_map = RISK_WEIGHTS[np.clip(seg_class_map, 0, len(RISK_WEIGHTS) - 1)]
    prox = np.clip(proximity_map.astype(np.float32), 0.0, 1.0)
    raw_risk = weight_map * np.power(prox, float(gamma))

    # Marine snow / particulate suppression via median blur + lightweight morphological opening
    k = max(3, int(denoise_ksize) | 1)
    risk_u8 = np.clip(raw_risk * 255.0, 0, 255).astype(np.uint8)
    denoised = cv2.medianBlur(risk_u8, k)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    opened = cv2.morphologyEx(denoised, cv2.MORPH_OPEN, kernel)
    return (opened.astype(np.float32) / 255.0).clip(0.0, 1.0)


def compute_3x3_sector_risks(risk_map: np.ndarray, percentile: float = 95.0) -> np.ndarray:
    """Split HxW risk map into 3x3 sectors and take the 95th percentile per sector."""
    h, w = risk_map.shape
    row_edges = [0, h // 3, (2 * h) // 3, h]
    col_edges = [0, w // 3, (2 * w) // 3, w]
    grid = np.zeros((3, 3), dtype=np.float32)
    for r in range(3):
        for c in range(3):
            patch = risk_map[row_edges[r] : row_edges[r + 1], col_edges[c] : col_edges[c + 1]]
            grid[r, c] = float(np.percentile(patch, percentile)) if patch.size > 0 else 0.0
    return grid


def compute_25d_control(
    seg_class_map: np.ndarray,
    proximity_map: np.ndarray,
    params: Optional[ControllerParams] = None,
    ema_state: Optional[EMAState] = None,
) -> Tuple[np.ndarray, ControlCommand]:
    """Compute denoised 2.5D risk map and steering command (Surge, Yaw, Heave)."""
    p = params or ControllerParams()
    risk_map = compute_pixel_risk_map(
        seg_class_map=seg_class_map,
        proximity_map=proximity_map,
        gamma=p.gamma,
        denoise_ksize=p.denoise_ksize,
    )
    grid = compute_3x3_sector_risks(risk_map, percentile=p.percentile)

    s_center = float(grid[1, 1])
    # Emphasize forward-band sectors so distant seabed at bottom corners does not falsely dominate steering
    s_left = float(0.20 * grid[0, 0] + 0.65 * grid[1, 0] + 0.15 * grid[2, 0])
    s_right = float(0.20 * grid[0, 2] + 0.65 * grid[1, 2] + 0.15 * grid[2, 2])
    s_top = float(0.25 * grid[0, 0] + 0.50 * grid[0, 1] + 0.25 * grid[0, 2])
    s_bottom = float(0.20 * grid[2, 0] + 0.60 * grid[2, 1] + 0.20 * grid[2, 2])
    forward_corridor_risk = float(max(grid[1, 1], 0.85 * grid[1, 0], 0.85 * grid[1, 2], 0.70 * grid[0, 1]))
    max_sector = float(grid.max())

    # Check high-priority safety objects: HD (1: diver) and RO (4: robot)
    h, w = seg_class_map.shape
    center_band = slice(h // 6, (5 * h) // 6), slice(w // 6, (5 * w) // 6)
    diver_pixels = risk_map[center_band][seg_class_map[center_band] == 1]
    diver_risk = float(np.percentile(diver_pixels, 95)) if diver_pixels.size >= 40 else 0.0

    # Identify dominant hazard class in risk-weighted center region
    center_seg = seg_class_map[h // 3 : (2 * h) // 3, w // 3 : (2 * w) // 3]
    center_r = risk_map[h // 3 : (2 * h) // 3, w // 3 : (2 * w) // 3]
    best_cls = "BW"
    best_score = 0.02
    for cid in range(1, len(CLASS_CODES)):
        m = center_seg == cid
        if np.any(m):
            score = float(center_r[m].mean() * (m.mean() ** 0.35))
            if score > best_score:
                best_score = score
                best_cls = CLASS_CODES[cid]

    # Raw steering commands
    raw_yaw = float(np.clip(p.k_p * (s_left - s_right), -1.0, 1.0))
    # Apply deadzone to seabed-induced heave when forward corridor is clear
    effective_heave_diff = max(0.0, s_bottom - 0.30) - s_top if s_bottom > s_top else (s_bottom - s_top)
    raw_heave = float(np.clip(p.k_z * effective_heave_diff, -1.0, 1.0))

    if diver_risk >= p.stop_threshold * 0.78:
        status = "YIELD TO DIVER"
        raw_surge = 0.0
        advisory = "근접 다이버가 감지되었습니다. 전진을 정지하고 안전 거리를 유지하며 양보합니다."
    elif s_center >= p.reverse_threshold:
        status = "STOP"
        raw_surge = -0.35
        advisory = "전방 중앙 충돌 위험이 매우 높습니다. 역추진 제동을 작동합니다."
    elif s_center >= p.stop_threshold:
        status = "STOP"
        raw_surge = 0.0
        advisory = "전방 중앙 위험도가 정지 임계값을 초과하여 전진을 중단합니다."
    elif (
        s_center >= p.avoid_threshold
        or forward_corridor_risk >= p.avoid_threshold * 1.25
        or abs(raw_yaw) >= 0.28
    ):
        status = "AVOID"
        raw_surge = float(np.clip(1.0 - (s_center / max(p.stop_threshold, 1e-4)) * 0.85, 0.15, 0.90))
        steer_dir = "우측 회피" if raw_yaw > 0.08 else ("좌측 회피" if raw_yaw < -0.08 else "중앙 유지")
        vert_dir = "상승" if raw_heave > 0.08 else ("하강" if raw_heave < -0.08 else "수심 유지")
        advisory = f"전방 장애물({best_cls}) 감지 — {steer_dir} 및 {vert_dir} 조향을 수행합니다."
    else:
        status = "CRUISE"
        raw_surge = float(np.clip(1.0 - 0.5 * s_center, 0.65, 1.0))
        advisory = "전방 항로가 안전합니다. 정상 순항 속도를 유지합니다."

    if ema_state is not None:
        surge, yaw, heave = ema_state.update(raw_surge, raw_yaw, raw_heave, alpha=p.ema_alpha)
    else:
        # Single-frame preview: show EMA-damped preview relative to neutral cruise when alpha < 1
        surge, yaw, heave = raw_surge, raw_yaw, raw_heave

    cmd = ControlCommand(
        status=status,
        surge=round(surge, 3),
        yaw=round(yaw, 3),
        heave=round(heave, 3),
        raw_surge=round(raw_surge, 3),
        raw_yaw=round(raw_yaw, 3),
        raw_heave=round(raw_heave, 3),
        center_risk=round(s_center, 3),
        max_sector_risk=round(max_sector, 3),
        diver_risk=round(diver_risk, 3),
        sector_grid=[[round(float(grid[r, c]), 3) for c in range(3)] for r in range(3)],
        left_risk=round(s_left, 3),
        right_risk=round(s_right, 3),
        top_risk=round(s_top, 3),
        bottom_risk=round(s_bottom, 3),
        dominant_hazard_class=best_cls,
        advisory=advisory,
    )
    return risk_map, cmd


def compute_2d_area_baseline(
    seg_class_map: np.ndarray,
    stop_threshold: float = 0.55,
    avoid_threshold: float = 0.28,
) -> Dict[str, object]:
    """2D area-only avoidance baseline (no depth information: C(x, y) = 1.0)."""
    ones_prox = np.ones_like(seg_class_map, dtype=np.float32)
    params = ControllerParams(gamma=1.0, stop_threshold=stop_threshold, avoid_threshold=avoid_threshold)
    _, cmd = compute_25d_control(seg_class_map, ones_prox, params=params)
    return {
        "status": cmd.status,
        "center_risk": cmd.center_risk,
        "max_sector_risk": cmd.max_sector_risk,
        "surge": cmd.surge,
    }
