"""Safely extract suim_avoidance.zip, verify image/mask integrity, and remove only the uploaded archive."""

from __future__ import annotations

import zipfile
from pathlib import Path

from src.suim_dataset import discover_suim_pairs, resolve_suim_root


def main() -> None:
    zip_path = Path("data/suim_avoidance.zip")
    out_dir = Path("data/suim_avoidance")
    out_dir.mkdir(parents=True, exist_ok=True)

    if zip_path.exists():
        print(f"[EXTRACT] Extracting {zip_path} -> {out_dir} ...", flush=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(out_dir)

    root = resolve_suim_root(out_dir)
    tv_pairs = discover_suim_pairs(root / "train_val" / "images", root / "train_val" / "masks")
    test_pairs = discover_suim_pairs(root / "TEST" / "images", root / "TEST" / "masks")
    print(f"[VERIFY] root={root}, train_val_pairs={len(tv_pairs)}, test_pairs={len(test_pairs)}", flush=True)

    if len(tv_pairs) < 1500 or len(test_pairs) < 100:
        raise RuntimeError(f"Dataset integrity check failed: train_val={len(tv_pairs)}, test={len(test_pairs)}")

    if zip_path.exists():
        zip_path.unlink()
        print(f"[CLEANUP] Removed uploaded archive {zip_path} to reclaim disk space.", flush=True)


if __name__ == "__main__":
    main()
