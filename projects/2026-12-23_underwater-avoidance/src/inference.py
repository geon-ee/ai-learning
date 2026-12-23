"""Dual-branch inference engine: SegFormer-B2 + Depth Anything V2 + 2.5D Controller."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms.functional as TF

from src.controller import ControlCommand, ControllerParams, EMAState, compute_25d_control
from src.depth_model import DepthProximityEstimator
from src.suim_dataset import IMAGENET_MEAN, IMAGENET_STD
from src.train_segformer import build_segformer


class UnderwaterAvoidanceEngine:
    """Runs Branch A (SegFormer-B2) + Branch B (Depth Anything V2) + 2.5D Controller."""

    def __init__(
        self,
        seg_ckpt_path: Path = Path("checkpoints/segformer_b2_best.pt"),
        depth_model_name: str = "depth-anything/Depth-Anything-V2-Small-hf",
        device: str = "cuda",
    ) -> None:
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(seg_ckpt_path, map_location="cpu", weights_only=False)
        self.seg_model_name = str(ckpt.get("model_name", "nvidia/segformer-b2-finetuned-ade-512-512"))
        self.image_size = int(ckpt.get("image_size", 512))

        self.seg_model = build_segformer(self.seg_model_name)
        self.seg_model.load_state_dict(ckpt["state_dict"])
        self.seg_model.to(self.device)
        self.seg_model.eval()

        self.depth_estimator = DepthProximityEstimator(model_name=depth_model_name, device=self.device)

    @torch.no_grad()
    def predict_segmentation(self, image_rgb: np.ndarray, use_amp: bool = True) -> np.ndarray:
        """Predict HxW uint8 SUIM class index map (0..7) at the input image resolution."""
        h, w = image_rgb.shape[:2]
        pil_img = Image.fromarray(image_rgb)
        resized = TF.resize(pil_img, [self.image_size, self.image_size], interpolation=TF.InterpolationMode.BILINEAR)
        tensor = TF.normalize(TF.to_tensor(resized), mean=IMAGENET_MEAN, std=IMAGENET_STD).unsqueeze(0)
        tensor = tensor.to(self.device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=use_amp and self.device.type == "cuda"):
            outputs = self.seg_model(pixel_values=tensor)
            logits = F.interpolate(outputs.logits, size=(h, w), mode="bilinear", align_corners=False)

        return logits.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)

    @torch.no_grad()
    def predict_seg_and_depth(
        self,
        image_rgb: np.ndarray,
        use_amp: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
        """Run both vision branches and return (seg_map, proximity_map, timings_ms)."""
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        seg_map = self.predict_segmentation(image_rgb, use_amp=use_amp)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        prox_map = self.depth_estimator.predict_proximity(image_rgb, target_hw=image_rgb.shape[:2], use_amp=use_amp)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t2 = time.perf_counter()

        timings = {
            "seg_ms": round((t1 - t0) * 1000.0, 2),
            "depth_ms": round((t2 - t1) * 1000.0, 2),
            "total_vision_ms": round((t2 - t0) * 1000.0, 2),
        }
        return seg_map, prox_map, timings

    def run_frame(
        self,
        image_rgb: np.ndarray,
        params: Optional[ControllerParams] = None,
        ema_state: Optional[EMAState] = None,
        use_amp: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, ControlCommand, Dict[str, float]]:
        seg_map, prox_map, timings = self.predict_seg_and_depth(image_rgb, use_amp=use_amp)
        t0 = time.perf_counter()
        risk_map, cmd = compute_25d_control(seg_map, prox_map, params=params, ema_state=ema_state)
        t1 = time.perf_counter()
        timings["controller_ms"] = round((t1 - t0) * 1000.0, 2)
        timings["total_ms"] = round(timings["total_vision_ms"] + timings["controller_ms"], 2)
        return seg_map, prox_map, risk_map, cmd, timings
