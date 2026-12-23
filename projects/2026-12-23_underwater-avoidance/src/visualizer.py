"""Refined, low-saturation engineering visualizations for 2.5D avoidance."""

from __future__ import annotations

from typing import Dict, Tuple

import cv2
import numpy as np

from src.controller import ControlCommand

# Muted, eye-friendly RGB palette for SUIM 8 classes (NO neon or harsh primaries)
SEG_PALETTE_RGB = np.array(
    [
        [44, 62, 80],     # 0 BW: Deep Slate
        [184, 74, 74],    # 1 HD: Terracotta Crimson (Human Diver)
        [94, 128, 104],   # 2 PF: Olive Sage (Plants)
        [140, 109, 86],   # 3 WR: Warm Umber (Wrecks)
        [122, 92, 135],   # 4 RO: Muted Plum Slate (Robots)
        [183, 129, 58],   # 5 RI: Muted Amber Ochre (Reefs)
        [61, 122, 120],   # 6 FV: Deep Muted Teal (Fish)
        [184, 168, 138],  # 7 SR: Warm Sand (Sea-floor)
    ],
    dtype=np.uint8,
)

STATUS_COLORS_RGB: Dict[str, Tuple[int, int, int]] = {
    "CRUISE": (46, 111, 109),          # #2E6F6D Deep Teal / Sage
    "AVOID": (183, 129, 58),           # #B7813A Muted Amber
    "STOP": (184, 74, 74),             # #B84A4A Terracotta Crimson
    "REVERSE": (184, 74, 74),          # #B84A4A Terracotta Crimson
    "YIELD TO DIVER": (184, 74, 74),   # #B84A4A Terracotta Crimson
}


def _build_risk_lut_rgb() -> np.ndarray:
    """Custom perceptually smooth LUT: Dark Slate -> Deep Teal -> Muted Amber -> Terracotta."""
    stops = [
        (0.00, np.array([30, 41, 59], dtype=np.float32)),    # #1E293B Dark Slate
        (0.28, np.array([46, 111, 109], dtype=np.float32)),  # #2E6F6D Deep Teal
        (0.62, np.array([183, 129, 58], dtype=np.float32)),  # #B7813A Muted Amber
        (1.00, np.array([184, 74, 74], dtype=np.float32)),   # #B84A4A Terracotta
    ]
    lut = np.zeros((256, 3), dtype=np.uint8)
    for i in range(256):
        t = i / 255.0
        for (t0, c0), (t1, c1) in zip(stops[:-1], stops[1:]):
            if t0 <= t <= t1:
                alpha = (t - t0) / max(t1 - t0, 1e-6)
                lut[i] = np.clip((1.0 - alpha) * c0 + alpha * c1, 0, 255).astype(np.uint8)
                break
    return lut


RISK_LUT_RGB = _build_risk_lut_rgb()


def render_segmentation_overlay(image_rgb: np.ndarray, seg_class_map: np.ndarray, alpha: float = 0.48) -> np.ndarray:
    """Alpha-blend original image with muted SUIM segmentation palette."""
    h, w = image_rgb.shape[:2]
    if seg_class_map.shape != (h, w):
        seg_resized = cv2.resize(seg_class_map.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    else:
        seg_resized = seg_class_map.astype(np.uint8)

    color_mask = SEG_PALETTE_RGB[np.clip(seg_resized, 0, 7)]
    # Keep background water slightly subtler so foreground structures stand out cleanly
    fg_mask = (seg_resized != 0)[..., None].astype(np.float32)
    per_pixel_alpha = alpha * (0.35 + 0.65 * fg_mask)
    blended = image_rgb.astype(np.float32) * (1.0 - per_pixel_alpha) + color_mask.astype(np.float32) * per_pixel_alpha
    return np.clip(blended, 0, 255).astype(np.uint8)


def render_depth_map(proximity_map: np.ndarray) -> np.ndarray:
    """Render normalized proximity C(x, y) in [0, 1] using perceptually uniform CIVIDIS colormap."""
    u8 = np.clip(proximity_map * 255.0, 0, 255).astype(np.uint8)
    bgr = cv2.applyColorMap(u8, cv2.COLORMAP_CIVIDIS)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def render_risk_map(image_rgb: np.ndarray, risk_map: np.ndarray, blend: float = 0.72) -> np.ndarray:
    """Render 2.5D risk map with custom Slate-Teal-Amber-Terracotta LUT over subtle grayscale context."""
    h, w = image_rgb.shape[:2]
    if risk_map.shape != (h, w):
        risk_resized = cv2.resize(risk_map.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        risk_resized = risk_map
    u8 = np.clip(risk_resized * 255.0, 0, 255).astype(np.uint8)
    risk_rgb = RISK_LUT_RGB[u8]

    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    gray_rgb = np.stack([gray, gray, gray], axis=-1).astype(np.float32) * 0.65
    blended = gray_rgb * (1.0 - blend) + risk_rgb.astype(np.float32) * blend
    return np.clip(blended, 0, 255).astype(np.uint8)


def _draw_rounded_rect(
    img: np.ndarray,
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    color: Tuple[int, int, int],
    alpha: float = 0.78,
    radius: int = 8,
) -> None:
    overlay = img.copy()
    x1, y1 = pt1
    x2, y2 = pt2
    r = min(radius, (x2 - x1) // 2, (y2 - y1) // 2)
    cv2.rectangle(overlay, (x1 + r, y1), (x2 - r, y2), color, -1)
    cv2.rectangle(overlay, (x1, y1 + r), (x2, y2 - r), color, -1)
    cv2.circle(overlay, (x1 + r, y1 + r), r, color, -1)
    cv2.circle(overlay, (x2 - r, y1 + r), r, color, -1)
    cv2.circle(overlay, (x1 + r, y2 - r), r, color, -1)
    cv2.circle(overlay, (x2 - r, y2 - r), r, color, -1)
    cv2.addWeighted(overlay, alpha, img, 1.0 - alpha, 0, img)


def render_hud_overlay(
    image_rgb: np.ndarray,
    risk_map: np.ndarray,
    cmd: ControlCommand,
    stop_threshold: float = 0.55,
    avoid_threshold: float = 0.28,
) -> np.ndarray:
    """Draw 3x3 sector grid, subtle per-sector risk readouts, steering vector arrow, and capsule HUD."""
    canvas = image_rgb.copy()
    h, w = canvas.shape[:2]

    # Subtle dark tint on high-risk areas for legibility
    u8 = np.clip(risk_map * 255.0, 0, 255).astype(np.uint8)
    if u8.shape != (h, w):
        u8 = cv2.resize(u8, (w, h), interpolation=cv2.INTER_LINEAR)
    risk_rgb = RISK_LUT_RGB[u8]
    risk_alpha = np.clip((u8.astype(np.float32) / 255.0) * 0.42, 0.0, 0.42)[..., None]
    canvas = np.clip(canvas.astype(np.float32) * (1.0 - risk_alpha) + risk_rgb.astype(np.float32) * risk_alpha, 0, 255).astype(np.uint8)

    # Crisp 1px 3x3 sector lines
    row_edges = [0, h // 3, (2 * h) // 3, h]
    col_edges = [0, w // 3, (2 * w) // 3, w]
    grid_overlay = canvas.copy()
    line_color = (228, 231, 236)
    for y in row_edges[1:-1]:
        cv2.line(grid_overlay, (0, y), (w, y), line_color, 1, cv2.LINE_AA)
    for x in col_edges[1:-1]:
        cv2.line(grid_overlay, (x, 0), (x, h), line_color, 1, cv2.LINE_AA)
    cv2.addWeighted(grid_overlay, 0.62, canvas, 0.38, 0, canvas)

    # Sector risk capsule tags
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.38, min(0.52, w / 1150.0))
    for r in range(3):
        for c in range(3):
            val = cmd.sector_grid[r][c]
            x0, x1 = col_edges[c], col_edges[c + 1]
            y0, y1 = row_edges[r], row_edges[r + 1]
            if val >= stop_threshold:
                tag_col = (184, 74, 74)
            elif val >= avoid_threshold:
                tag_col = (183, 129, 58)
            else:
                tag_col = (30, 41, 59)

            label = f"{val:.2f}"
            (tw, th), _ = cv2.getTextSize(label, font, scale, 1)
            bx = x1 - tw - 16
            by = y1 - th - 14
            if r == 0 and c == 0:
                bx = x1 - tw - 16
                by = y1 - th - 14
            _draw_rounded_rect(canvas, (bx - 5, by - 4), (bx + tw + 6, by + th + 6), tag_col, alpha=0.76, radius=5)
            cv2.putText(canvas, label, (bx, by + th), font, scale, (248, 250, 252), 1, cv2.LINE_AA)

    # Center reticle & steering vector arrow
    cx, cy = w // 2, h // 2
    status_col = STATUS_COLORS_RGB.get(cmd.status, (46, 111, 109))
    cv2.circle(canvas, (cx, cy), 5, (248, 250, 252), 1, cv2.LINE_AA)
    cv2.circle(canvas, (cx, cy), 2, status_col, -1, cv2.LINE_AA)

    max_len = min(w, h) * 0.28
    dx = int(round(cmd.yaw * max_len))
    dy = int(round(-cmd.heave * max_len))
    if cmd.status in {"STOP", "REVERSE", "YIELD TO DIVER"} and abs(dx) < 8 and abs(dy) < 8:
        # Draw subtle hold ring around center
        cv2.circle(canvas, (cx, cy), int(min(w, h) * 0.09), status_col, 2, cv2.LINE_AA)
    else:
        # Always show forward cue if cruise with small yaw/heave
        if abs(dx) < 6 and abs(dy) < 6:
            dy = -int(min(w, h) * 0.11)
        end_pt = (cx + dx, cy + dy)
        cv2.arrowedLine(canvas, (cx, cy), end_pt, (248, 250, 252), 3, cv2.LINE_AA, tipLength=0.22)
        cv2.arrowedLine(canvas, (cx, cy), end_pt, status_col, 2, cv2.LINE_AA, tipLength=0.22)

    # Top-left clean translucent HUD capsule
    pad = 12
    title_scale = max(0.45, min(0.58, w / 980.0))
    sub_scale = max(0.36, min(0.46, w / 1200.0))
    status_text = cmd.status
    telemetry_text = f"SURGE {cmd.surge:+.2f}  |  YAW {cmd.yaw:+.2f}  |  HEAVE {cmd.heave:+.2f}"
    (tw1, th1), _ = cv2.getTextSize(status_text, font, title_scale, 1)
    (tw2, th2), _ = cv2.getTextSize(telemetry_text, font, sub_scale, 1)
    box_w = max(tw1 + 26, tw2 + 20)
    box_h = th1 + th2 + 24

    _draw_rounded_rect(canvas, (pad, pad), (pad + box_w, pad + box_h), (17, 24, 39), alpha=0.80, radius=10)
    cv2.circle(canvas, (pad + 12, pad + 9 + th1 // 2), 4, status_col, -1, cv2.LINE_AA)
    cv2.putText(canvas, status_text, (pad + 22, pad + 9 + th1), font, title_scale, (248, 250, 252), 1, cv2.LINE_AA)
    cv2.putText(canvas, telemetry_text, (pad + 10, pad + 17 + th1 + th2), font, sub_scale, (203, 213, 225), 1, cv2.LINE_AA)

    return canvas


def build_four_panel_preview(
    image_rgb: np.ndarray,
    seg_class_map: np.ndarray,
    proximity_map: np.ndarray,
    risk_map: np.ndarray,
    cmd: ControlCommand,
    stop_threshold: float = 0.55,
    avoid_threshold: float = 0.28,
) -> np.ndarray:
    """Create a clean 2x2 engineering summary image for outputs/samples/."""
    panel_w, panel_h = 480, 320
    img = cv2.resize(image_rgb, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
    seg = cv2.resize(seg_class_map.astype(np.uint8), (panel_w, panel_h), interpolation=cv2.INTER_NEAREST)
    prox = cv2.resize(proximity_map.astype(np.float32), (panel_w, panel_h), interpolation=cv2.INTER_LINEAR)
    risk = cv2.resize(risk_map.astype(np.float32), (panel_w, panel_h), interpolation=cv2.INTER_LINEAR)

    p1 = render_segmentation_overlay(img, seg)
    p2 = render_depth_map(prox)
    p3 = render_risk_map(img, risk)
    p4 = render_hud_overlay(img, risk, cmd, stop_threshold=stop_threshold, avoid_threshold=avoid_threshold)

    labels = [
        "1. Semantic Segmentation (SUIM)",
        "2. Proximity Map (Depth Anything V2, CIVIDIS)",
        "3. 2.5D Fused Risk Map",
        "4. 3x3 Sector Grid & Steering HUD",
    ]
    panels = []
    for p, title in zip([p1, p2, p3, p4], labels):
        bar = np.full((28, panel_w, 3), (247, 248, 250), dtype=np.uint8)
        cv2.putText(bar, title, (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (17, 24, 39), 1, cv2.LINE_AA)
        panels.append(np.vstack([bar, p]))

    gap = 10
    bg = (228, 231, 236)
    h_sep = np.full((panels[0].shape[0], gap, 3), bg, dtype=np.uint8)
    top_row = np.hstack([panels[0], h_sep, panels[1]])
    bot_row = np.hstack([panels[2], h_sep, panels[3]])
    v_sep = np.full((gap, top_row.shape[1], 3), bg, dtype=np.uint8)
    return np.vstack([top_row, v_sep, bot_row])
