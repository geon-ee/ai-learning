"""Branch B: Depth Anything V2 proximity estimator C(x, y) in [0, 1]."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation


class DepthProximityEstimator:
    """Wraps Depth Anything V2 to produce normalized proximity maps C(x, y) in [0, 1].

    Depth Anything V2 Small predicts relative inverse depth (higher = closer to camera).
    Robust percentile normalization maps this into [0, 1] where 1.0 = nearest obstacle.
    """

    def __init__(
        self,
        model_name: str = "depth-anything/Depth-Anything-V2-Small-hf",
        device: torch.device | str = "cuda",
    ) -> None:
        self.model_name = model_name
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModelForDepthEstimation.from_pretrained(model_name, use_kernels=False).to(self.device)
        self.model.eval()

    @torch.no_grad()
    def predict_proximity(
        self,
        image_rgb: np.ndarray,
        target_hw: Tuple[int, int] | None = None,
        use_amp: bool = True,
    ) -> np.ndarray:
        """Predict HxW float32 proximity map C(x, y) in [0, 1] (1.0 = closest)."""
        h, w = image_rgb.shape[:2]
        out_hw = target_hw if target_hw is not None else (h, w)

        pil_img = Image.fromarray(image_rgb)
        inputs = self.processor(images=pil_img, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=use_amp and self.device.type == "cuda"):
            outputs = self.model(pixel_values=pixel_values)
            pred = outputs.predicted_depth  # [1, H', W']
            pred_resized = F.interpolate(
                pred.unsqueeze(1),
                size=out_hw,
                mode="bicubic",
                align_corners=False,
            ).squeeze(0).squeeze(0)

        raw = pred_resized.float().cpu().numpy()
        p_low, p_high = np.percentile(raw, [2.0, 98.0])
        denom = max(float(p_high - p_low), 1e-6)
        proximity = np.clip((raw - float(p_low)) / denom, 0.0, 1.0).astype(np.float32)
        return proximity
