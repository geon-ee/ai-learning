"""Mask integrity and SUIM preprocessing verification tests."""

from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from src.suim_dataset import (
    CLASS_CODES,
    NUM_CLASSES,
    SUIM_CLASSES,
    bgr_mask_to_class_id,
    compute_class_distribution,
    get_train_val_test_splits,
    rgb_mask_to_class_id,
)


def test_rgb_and_bgr_threshold_mapping_consistency() -> None:
    """Verify synthetic noisy RGB/BGR masks map to exact SUIM 0..7 class IDs."""
    rgb_patch = np.zeros((8, 1, 3), dtype=np.uint8)
    for cls in SUIM_CLASSES:
        cid = int(cls["id"])
        r, g, b = cls["rgb"]
        # Inject realistic compression noise (+/- 18) around 0 and 255
        rgb_patch[cid, 0] = [
            240 if r == 255 else 15,
            242 if g == 255 else 12,
            238 if b == 255 else 18,
        ]

    ids_rgb = rgb_mask_to_class_id(rgb_patch)
    ids_bgr = bgr_mask_to_class_id(rgb_patch[..., ::-1])

    assert ids_rgb.ravel().tolist() == list(range(NUM_CLASSES))
    assert np.array_equal(ids_rgb, ids_bgr)


def test_real_suim_masks_and_class_distribution() -> None:
    """Inspect real SUIM dataset masks for RGB/BGR consistency, valid ranges, and class presence."""
    data_dir = Path(os.environ.get("SUIM_DATA_DIR", "data/suim_avoidance"))
    train_pairs, val_pairs, test_pairs = get_train_val_test_splits(data_dir)

    assert len(train_pairs) + len(val_pairs) >= 1500, f"Unexpected train_val count: {len(train_pairs) + len(val_pairs)}"
    assert len(test_pairs) >= 100, f"Unexpected test count: {len(test_pairs)}"

    # Check 20 real masks across train_val and test for PIL(RGB) vs OpenCV(BGR) exact match
    sample_pairs = train_pairs[:10] + test_pairs[:10]
    non_exact_channels = 0
    for pair in sample_pairs:
        pil_rgb = np.array(Image.open(pair.mask_path).convert("RGB"))
        cv_bgr = cv2.imread(str(pair.mask_path), cv2.IMREAD_COLOR)
        assert cv_bgr is not None, f"Failed to read mask with OpenCV: {pair.mask_path}"
        assert pil_rgb.shape == cv_bgr.shape

        unique_vals = np.unique(pil_rgb)
        if not set(unique_vals.tolist()).issubset({0, 255}):
            non_exact_channels += 1

        id_from_pil = rgb_mask_to_class_id(pil_rgb)
        id_from_cv = bgr_mask_to_class_id(cv_bgr)
        assert np.array_equal(id_from_pil, id_from_cv), f"RGB/BGR mismatch on {pair.mask_path}"
        assert id_from_pil.min() >= 0 and id_from_pil.max() < NUM_CLASSES

    # Verify all 8 SUIM classes appear in train_val distribution
    counts = compute_class_distribution(train_pairs + val_pairs)
    total = int(counts.sum())
    assert total > 0
    for cid, code in enumerate(CLASS_CODES):
        assert counts[cid] > 0, f"Class {cid} ({code}) has 0 pixels in dataset!"

    report = {
        "train_count": len(train_pairs),
        "val_count": len(val_pairs),
        "test_count": len(test_pairs),
        "checked_sample_masks": len(sample_pairs),
        "masks_with_intermediate_pixel_values": non_exact_channels,
        "class_pixel_share_pct": {
            CLASS_CODES[i]: round(float(counts[i]) / total * 100.0, 3) for i in range(NUM_CLASSES)
        },
    }
    out_path = Path("outputs/mask_validation.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
