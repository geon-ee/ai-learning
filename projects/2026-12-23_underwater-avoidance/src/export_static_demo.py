"""Export a 100% static, serverless GitHub Pages / file:// HTML demo bundle into docs/data.js."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
from PIL import Image

from src.inference import UnderwaterAvoidanceEngine
from src.suim_dataset import (
    CLASS_CODES,
    RISK_WEIGHTS,
    discover_suim_pairs,
    resolve_suim_root,
)
from src.visualizer import RISK_LUT_RGB, SEG_PALETTE_RGB

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = PROJECT_ROOT / "docs"
METRICS_PATH = PROJECT_ROOT / "outputs" / "metrics.json"
CATALOG_PATH = PROJECT_ROOT / "outputs" / "samples" / "catalog.json"
SEQ_DEMO_PATH = PROJECT_ROOT / "outputs" / "samples" / "sequence_ema_demo.json"
CKPT_PATH = PROJECT_ROOT / "checkpoints" / "segformer_b2_best.pt"

CLASS_NAMES_KO = {
    "BW": "배경 수역",
    "HD": "다이버",
    "PF": "해초·수초",
    "WR": "난파선·구조물",
    "RO": "수중 로봇·장비",
    "RI": "산호초·암초",
    "FV": "어류·해양생물",
    "SR": "모래·해저면",
}

CURATED_KO = {
    "diver_close": ("근접 다이버 조우", "다이버 안전 양보"),
    "wreck_obstacle": ("침몰 난파선 장애물", "충돌 위험 정지"),
    "reef_corridor": ("밀집 산호초 협로", "측면 회피 조향"),
    "robot_instrument": ("수중 로봇·장비 근접", "주요 장비 보호"),
    "distant_terrain": ("원거리 해저면·암초", "2.5D 깊이 이점"),
    "open_marine_life": ("어류 및 개방 수역", "정상 안전 순항"),
}

CAT_LABELS = {
    "d": "다이버 장면",
    "f": "어류·산호 장면",
    "w": "난파선·구조물",
    "n": "로봇·기타 장면",
}


def _b64_jpeg(img_rgb: np.ndarray, quality: int = 80) -> str:
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    assert ok
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _b64_png_gray(gray_u8: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", gray_u8, [int(cv2.IMWRITE_PNG_COMPRESSION), 9])
    assert ok
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _build_cividis_lut() -> List[List[int]]:
    ramp = np.arange(256, dtype=np.uint8).reshape(1, 256)
    bgr = cv2.applyColorMap(ramp, cv2.COLORMAP_CIVIDIS)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).reshape(256, 3)
    return rgb.tolist()


def main() -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    seq_demo = json.loads(SEQ_DEMO_PATH.read_text(encoding="utf-8"))

    metrics["palette"] = [
        {
            "id": i,
            "code": CLASS_CODES[i],
            "name": CLASS_NAMES_KO[CLASS_CODES[i]],
            "weight": float(RISK_WEIGHTS[i]),
            "color": "#{:02X}{:02X}{:02X}".format(*SEG_PALETTE_RGB[i].tolist()),
        }
        for i in range(len(CLASS_CODES))
    ]

    # Collect 6 curated scenes + 18 additional balanced SUIM TEST scenes (24 total)
    root = resolve_suim_root(PROJECT_ROOT / "data" / "suim_avoidance")
    test_pairs = discover_suim_pairs(root / "TEST" / "images", root / "TEST" / "masks")
    pair_by_stem = {p.stem: p for p in test_pairs}

    selected: List[Dict[str, object]] = []
    used_stems = set()

    for item in catalog:
        stem = str(item["stem"])
        if stem not in pair_by_stem:
            continue
        used_stems.add(stem)
        title, tag = CURATED_KO.get(str(item["id"]), (str(item["title"]), str(item["tag"])))
        cat = stem[:1].lower() if stem[:1].lower() in CAT_LABELS else "n"
        selected.append(
            {
                "id": str(item["id"]),
                "stem": stem,
                "title": title,
                "tag": tag,
                "category": cat,
                "curated": True,
                "image_path": pair_by_stem[stem].image_path,
            }
        )

    # Pick evenly across categories d, f, w, n (5 each -> up to 24 total)
    by_cat: Dict[str, List[str]] = {"d": [], "f": [], "w": [], "n": []}
    for p in test_pairs:
        if p.stem in used_stems:
            continue
        c = p.stem[:1].lower() if p.stem[:1].lower() in by_cat else "n"
        by_cat[c].append(p.stem)

    target_extra = 18
    added = 0
    cursor = {k: 0 for k in by_cat}
    # Evenly stride through each category list
    for k, stems in by_cat.items():
        if len(stems) > 5:
            idx = np.linspace(0, len(stems) - 1, 5, dtype=int)
            by_cat[k] = [stems[i] for i in idx]

    while added < target_extra:
        progressed = False
        for k in ("d", "f", "w", "n"):
            if cursor[k] < len(by_cat[k]) and added < target_extra:
                stem = by_cat[k][cursor[k]]
                cursor[k] += 1
                used_stems.add(stem)
                selected.append(
                    {
                        "id": f"test:{stem}",
                        "stem": stem,
                        "title": stem,
                        "tag": CAT_LABELS[k],
                        "category": k,
                        "curated": False,
                        "image_path": pair_by_stem[stem].image_path,
                    }
                )
                added += 1
                progressed = True
        if not progressed:
            break

    print(f"[EXPORT] Running dual-branch inference for {len(selected)} static demo scenes...", flush=True)
    engine = UnderwaterAvoidanceEngine(seg_ckpt_path=CKPT_PATH, device="cuda")

    disp_w, disp_h = 480, 320
    map_w, map_h = 240, 160

    scenes_out = []
    for item in selected:
        img_rgb = np.array(Image.open(item["image_path"]).convert("RGB"))
        img_disp = cv2.resize(img_rgb, (disp_w, disp_h), interpolation=cv2.INTER_AREA)
        seg_map, prox_map, _ = engine.predict_seg_and_depth(img_disp, use_amp=True)

        seg_small = cv2.resize(seg_map.astype(np.uint8), (map_w, map_h), interpolation=cv2.INTER_NEAREST)
        prox_small = cv2.resize(
            np.clip(prox_map * 255.0, 0, 255).astype(np.uint8),
            (map_w, map_h),
            interpolation=cv2.INTER_AREA,
        )

        scenes_out.append(
            {
                "id": item["id"],
                "stem": item["stem"],
                "title": item["title"],
                "tag": item["tag"],
                "category": item["category"],
                "curated": item["curated"],
                "orig": _b64_jpeg(img_disp, quality=80),
                "seg": _b64_png_gray(seg_small),
                "prox": _b64_png_gray(prox_small),
            }
        )

    bundle = {
        "disp_size": [disp_w, disp_h],
        "map_size": [map_w, map_h],
        "risk_weights": [round(float(w), 2) for w in RISK_WEIGHTS.tolist()],
        "seg_palette": SEG_PALETTE_RGB.tolist(),
        "cividis_lut": _build_cividis_lut(),
        "risk_lut": RISK_LUT_RGB.tolist(),
        "metrics": metrics,
        "sequence_demo": seq_demo,
        "scenes": scenes_out,
    }

    js_text = "window.__STATIC_DEMO__ = " + json.dumps(bundle, ensure_ascii=False, separators=(",", ":")) + ";\n"
    out_path = DOCS_DIR / "data.js"
    out_path.write_text(js_text, encoding="utf-8")
    size_kb = out_path.stat().st_size / 1024.0
    print(f"[DONE] Exported {len(scenes_out)} scenes to {out_path} ({size_kb:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
