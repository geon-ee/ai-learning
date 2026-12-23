"""SUIM dataset loader and RGB-to-class-index preprocessing."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF

# Official SUIM 8-class specification (RGB binary bits -> index 0..7)
# Bit encoding: (R > 127)*4 + (G > 127)*2 + (B > 127)*1
SUIM_CLASSES: List[Dict[str, object]] = [
    {"id": 0, "code": "BW", "name": "Background Waterbody", "rgb": (0, 0, 0), "risk_weight": 0.0},
    {"id": 1, "code": "HD", "name": "Human Divers", "rgb": (0, 0, 255), "risk_weight": 1.0},
    {"id": 2, "code": "PF", "name": "Plants / Sea-grass", "rgb": (0, 255, 0), "risk_weight": 0.3},
    {"id": 3, "code": "WR", "name": "Wrecks / Ruins", "rgb": (0, 255, 255), "risk_weight": 0.8},
    {"id": 4, "code": "RO", "name": "Robots / Instruments", "rgb": (255, 0, 0), "risk_weight": 1.0},
    {"id": 5, "code": "RI", "name": "Reefs / Invertebrates", "rgb": (255, 0, 255), "risk_weight": 0.8},
    {"id": 6, "code": "FV", "name": "Fish / Vertebrates", "rgb": (255, 255, 0), "risk_weight": 0.3},
    {"id": 7, "code": "SR", "name": "Sand / Sea-floor", "rgb": (255, 255, 255), "risk_weight": 0.8},
]

NUM_CLASSES = 8
CLASS_CODES = [str(c["code"]) for c in SUIM_CLASSES]
CLASS_NAMES = [str(c["name"]) for c in SUIM_CLASSES]
RISK_WEIGHTS = np.array([float(c["risk_weight"]) for c in SUIM_CLASSES], dtype=np.float32)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def rgb_mask_to_class_id(mask_rgb: np.ndarray, threshold: int = 127) -> np.ndarray:
    """Convert an HxWx3 RGB uint8 mask to HxW int64 SUIM class indices (0..7).

    Thresholds each channel at > 127 to remove JPEG/compression artifacts.
    """
    if mask_rgb.ndim != 3 or mask_rgb.shape[2] < 3:
        raise ValueError(f"Expected HxWx3 RGB mask, got shape {mask_rgb.shape}")
    r = (mask_rgb[..., 0] > threshold).astype(np.int64)
    g = (mask_rgb[..., 1] > threshold).astype(np.int64)
    b = (mask_rgb[..., 2] > threshold).astype(np.int64)
    return (r << 2) | (g << 1) | b


def bgr_mask_to_class_id(mask_bgr: np.ndarray, threshold: int = 127) -> np.ndarray:
    """Convert an OpenCV HxWx3 BGR mask to HxW int64 SUIM class indices (0..7)."""
    if mask_bgr.ndim != 3 or mask_bgr.shape[2] < 3:
        raise ValueError(f"Expected HxWx3 BGR mask, got shape {mask_bgr.shape}")
    return rgb_mask_to_class_id(mask_bgr[..., ::-1], threshold=threshold)


@dataclass(frozen=True)
class SamplePair:
    stem: str
    image_path: Path
    mask_path: Path


def discover_suim_pairs(images_dir: Path, masks_dir: Path) -> List[SamplePair]:
    """Match image files (.jpg/.png) to top-level mask files (.bmp/.png) by stem."""
    img_map: Dict[str, Path] = {}
    for p in sorted(images_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
            img_map[p.stem] = p

    mask_map: Dict[str, Path] = {}
    for p in sorted(masks_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in {".bmp", ".png", ".jpg"}:
            mask_map[p.stem] = p

    common_stems = sorted(set(img_map.keys()) & set(mask_map.keys()))
    return [SamplePair(stem=s, image_path=img_map[s], mask_path=mask_map[s]) for s in common_stems]


def resolve_suim_root(data_dir: Path) -> Path:
    """Locate the directory containing train_val/ and TEST/ inside data_dir."""
    if (data_dir / "train_val" / "images").is_dir() and (data_dir / "TEST" / "images").is_dir():
        return data_dir
    for child in data_dir.iterdir():
        if child.is_dir() and (child / "train_val" / "images").is_dir():
            return child
    raise FileNotFoundError(f"Could not find SUIM train_val/ and TEST/ under {data_dir}")


def get_train_val_test_splits(
    data_dir: Path,
    val_ratio: float = 0.12,
    seed: int = 42,
    split_cache: Optional[Path] = None,
) -> Tuple[List[SamplePair], List[SamplePair], List[SamplePair]]:
    """Return deterministic (train, val, test) splits without touching TEST."""
    root = resolve_suim_root(data_dir)
    train_val_pairs = discover_suim_pairs(root / "train_val" / "images", root / "train_val" / "masks")
    test_pairs = discover_suim_pairs(root / "TEST" / "images", root / "TEST" / "masks")

    if len(train_val_pairs) == 0 or len(test_pairs) == 0:
        raise RuntimeError(
            f"Empty SUIM split detected: train_val={len(train_val_pairs)}, test={len(test_pairs)}"
        )

    rng = np.random.default_rng(seed)
    indices = np.arange(len(train_val_pairs))
    rng.shuffle(indices)
    n_val = max(1, int(round(len(train_val_pairs) * val_ratio)))
    val_idx = set(indices[:n_val].tolist())

    train_pairs = [p for i, p in enumerate(train_val_pairs) if i not in val_idx]
    val_pairs = [p for i, p in enumerate(train_val_pairs) if i in val_idx]

    if split_cache is not None:
        split_cache.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "seed": seed,
            "val_ratio": val_ratio,
            "train_count": len(train_pairs),
            "val_count": len(val_pairs),
            "test_count": len(test_pairs),
            "val_stems": [p.stem for p in val_pairs],
        }
        split_cache.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return train_pairs, val_pairs, test_pairs


def compute_class_distribution(pairs: Sequence[SamplePair]) -> np.ndarray:
    """Count total pixels per class (0..7) across a list of SamplePairs."""
    counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    for pair in pairs:
        mask = np.array(Image.open(pair.mask_path).convert("RGB"))
        cls_map = rgb_mask_to_class_id(mask)
        binc = np.bincount(cls_map.ravel(), minlength=NUM_CLASSES)
        counts += binc
    return counts


def compute_class_weights(pixel_counts: np.ndarray, power: float = 0.5, min_w: float = 0.5, max_w: float = 3.5) -> torch.Tensor:
    """Compute bounded inverse-frequency class weights normalized to mean 1.0."""
    freqs = pixel_counts.astype(np.float64) / max(1, pixel_counts.sum())
    nonzero = freqs[freqs > 0]
    median_freq = float(np.median(nonzero)) if len(nonzero) > 0 else 1.0 / NUM_CLASSES
    raw = np.where(freqs > 0, (median_freq / np.maximum(freqs, 1e-8)) ** power, 1.0)
    clipped = np.clip(raw, min_w, max_w)
    normalized = clipped / clipped.mean()
    return torch.tensor(normalized, dtype=torch.float32)


class SUIMDataset(Dataset):
    """PyTorch Dataset for SUIM semantic segmentation."""

    def __init__(
        self,
        pairs: Sequence[SamplePair],
        image_size: int = 512,
        augment: bool = False,
    ) -> None:
        self.pairs = list(pairs)
        self.image_size = image_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        pair = self.pairs[idx]
        image = Image.open(pair.image_path).convert("RGB")
        mask_rgb = np.array(Image.open(pair.mask_path).convert("RGB"))
        mask_id = Image.fromarray(rgb_mask_to_class_id(mask_rgb).astype(np.uint8))

        if self.augment:
            # Random horizontal flip
            if torch.rand(1).item() < 0.5:
                image = TF.hflip(image)
                mask_id = TF.hflip(mask_id)

            # Random resized crop (preserve most context for underwater scenes)
            if torch.rand(1).item() < 0.7:
                w, h = image.size
                scale = float(torch.empty(1).uniform_(0.72, 1.0).item())
                crop_h = max(32, int(h * scale))
                crop_w = max(32, int(w * scale))
                top = int(torch.randint(0, max(1, h - crop_h + 1), (1,)).item())
                left = int(torch.randint(0, max(1, w - crop_w + 1), (1,)).item())
                image = TF.crop(image, top, left, crop_h, crop_w)
                mask_id = TF.crop(mask_id, top, left, crop_h, crop_w)

            # Mild underwater color jitter (brightness/contrast/saturation/hue)
            if torch.rand(1).item() < 0.75:
                image = TF.adjust_brightness(image, float(torch.empty(1).uniform_(0.8, 1.2).item()))
                image = TF.adjust_contrast(image, float(torch.empty(1).uniform_(0.8, 1.2).item()))
                image = TF.adjust_saturation(image, float(torch.empty(1).uniform_(0.8, 1.25).item()))
                image = TF.adjust_hue(image, float(torch.empty(1).uniform_(-0.04, 0.04).item()))

        image = TF.resize(
            image,
            [self.image_size, self.image_size],
            interpolation=TF.InterpolationMode.BILINEAR,
        )
        mask_id = TF.resize(
            mask_id,
            [self.image_size, self.image_size],
            interpolation=TF.InterpolationMode.NEAREST,
        )

        pixel_values = TF.normalize(TF.to_tensor(image), mean=IMAGENET_MEAN, std=IMAGENET_STD)
        labels = torch.from_numpy(np.array(mask_id, dtype=np.int64))

        return {
            "pixel_values": pixel_values,
            "labels": labels,
            "stem": pair.stem,
            "image_path": str(pair.image_path),
            "mask_path": str(pair.mask_path),
        }
