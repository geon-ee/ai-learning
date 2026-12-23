"""FastAPI backend for the 2.5D Underwater Obstacle Avoidance & Virtual Steering Dashboard."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import tempfile
import time
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from src.controller import (
    ControllerParams,
    EMAState,
    compute_25d_control,
    compute_2d_area_baseline,
)
from src.inference import UnderwaterAvoidanceEngine
from src.suim_dataset import CLASS_CODES, CLASS_NAMES, RISK_WEIGHTS, discover_suim_pairs, resolve_suim_root
from src.visualizer import (
    SEG_PALETTE_RGB,
    render_depth_map,
    render_hud_overlay,
    render_risk_map,
    render_segmentation_overlay,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = PROJECT_ROOT / "web"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
SAMPLES_DIR = OUTPUTS_DIR / "samples"
METRICS_PATH = OUTPUTS_DIR / "metrics.json"
CATALOG_PATH = SAMPLES_DIR / "catalog.json"
SEQ_DEMO_PATH = SAMPLES_DIR / "sequence_ema_demo.json"
CKPT_PATH = PROJECT_ROOT / "checkpoints" / "segformer_b2_best.pt"

app = FastAPI(
    title="2.5D Underwater Obstacle Avoidance Simulator",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class _InferenceCache:
    """Bounded LRU cache storing vision outputs for instant slider recalculation."""

    def __init__(self, max_items: int = 24) -> None:
        self.max_items = max_items
        self._store: OrderedDict[str, Dict[str, object]] = OrderedDict()

    def get(self, key: str) -> Optional[Dict[str, object]]:
        if key not in self._store:
            return None
        self._store.move_to_end(key)
        return self._store[key]

    def put(self, key: str, value: Dict[str, object]) -> None:
        self._store[key] = value
        self._store.move_to_end(key)
        while len(self._store) > self.max_items:
            self._store.popitem(last=False)


_ENGINE: Optional[UnderwaterAvoidanceEngine] = None
_IMAGE_CACHE = _InferenceCache(max_items=32)
_VIDEO_CACHE = _InferenceCache(max_items=4)
_TEST_INDEX: Optional[Dict[str, Path]] = None

TEST_CATEGORY_LABELS: Dict[str, str] = {
    "d": "다이버 장면",
    "f": "어류·산호 장면",
    "w": "난파선·구조물",
    "n": "로봇·기타 장면",
}


def _get_test_index() -> Dict[str, Path]:
    global _TEST_INDEX
    if _TEST_INDEX is None:
        data_dir = PROJECT_ROOT / "data" / "suim_avoidance"
        if data_dir.is_dir():
            root = resolve_suim_root(data_dir)
            pairs = discover_suim_pairs(root / "TEST" / "images", root / "TEST" / "masks")
            _TEST_INDEX = {p.stem: p.image_path for p in pairs}
        else:
            _TEST_INDEX = {}
    return _TEST_INDEX


def _stem_category(stem: str) -> str:
    prefix = stem[:1].lower()
    return prefix if prefix in TEST_CATEGORY_LABELS else "n"


def get_engine() -> UnderwaterAvoidanceEngine:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = UnderwaterAvoidanceEngine(seg_ckpt_path=CKPT_PATH, device="cuda")
    return _ENGINE


def _encode_jpeg_data_uri(img_rgb: np.ndarray, quality: int = 88) -> str:
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Failed to encode visualization frame")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _resize_for_display(img_rgb: np.ndarray, max_w: int = 720) -> np.ndarray:
    h, w = img_rgb.shape[:2]
    if w <= max_w:
        return img_rgb
    scale = max_w / float(w)
    return cv2.resize(img_rgb, (max_w, max(64, int(round(h * scale)))), interpolation=cv2.INTER_AREA)


CLASS_NAMES_KO: Dict[str, str] = {
    "BW": "배경 수역",
    "HD": "다이버",
    "PF": "해초·수초",
    "WR": "난파선·구조물",
    "RO": "수중 로봇·장비",
    "RI": "산호초·암초",
    "FV": "어류·해양생물",
    "SR": "모래·해저면",
}

SAMPLE_KO_META: Dict[str, Tuple[str, str]] = {
    "diver_close": ("근접 다이버 조우", "다이버 안전 양보"),
    "wreck_obstacle": ("침몰 난파선 장애물", "충돌 위험 정지"),
    "reef_corridor": ("밀집 산호초 협로", "측면 회피 조향"),
    "robot_instrument": ("수중 로봇·장비 근접", "주요 장비 보호"),
    "distant_terrain": ("원거리 해저면·암초", "2.5D 깊이 이점"),
    "open_marine_life": ("어류 및 개방 수역", "정상 안전 순항"),
}


def _load_catalog() -> List[Dict[str, object]]:
    if not CATALOG_PATH.exists():
        return []
    raw = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    for item in raw:
        ko = SAMPLE_KO_META.get(str(item.get("id")))
        if ko is not None:
            item["title"] = ko[0]
            item["tag"] = ko[1]
    return raw


def _get_or_infer_sample(sample_id: str) -> Tuple[str, Dict[str, object]]:
    # Support browsing any of the 110 SUIM TEST images via "test:<stem>"
    if sample_id.startswith("test:"):
        stem = sample_id.split(":", 1)[1]
        cache_key = f"test:{stem}"
        cached = _IMAGE_CACHE.get(cache_key)
        if cached is not None:
            return cache_key, cached
        test_index = _get_test_index()
        if stem not in test_index:
            raise HTTPException(status_code=404, detail=f"Unknown TEST stem: {stem}")
        img_path = test_index[stem]
        img_rgb = _resize_for_display(np.array(Image.open(img_path).convert("RGB")))
        seg_map, prox_map, timings = get_engine().predict_seg_and_depth(img_rgb, use_amp=True)
        cat_label = TEST_CATEGORY_LABELS.get(_stem_category(stem), "테스트 장면")
        entry = {
            "image_rgb": img_rgb,
            "seg_map": seg_map,
            "prox_map": prox_map,
            "vision_timings": timings,
            "source_name": f"SUIM TEST · {stem} ({cat_label})",
            "sample_id": sample_id,
        }
        _IMAGE_CACHE.put(cache_key, entry)
        return cache_key, entry

    cache_key = f"sample:{sample_id}"
    cached = _IMAGE_CACHE.get(cache_key)
    if cached is not None:
        return cache_key, cached

    catalog = _load_catalog()
    match = next((c for c in catalog if c["id"] == sample_id), None)
    if match is None:
        raise HTTPException(status_code=404, detail=f"Unknown sample_id: {sample_id}")

    img_path = Path(str(match["image_path"]))
    if not img_path.is_absolute():
        img_path = PROJECT_ROOT / img_path
    if not img_path.exists():
        raise HTTPException(status_code=404, detail=f"Sample image not found: {img_path}")

    img_rgb = _resize_for_display(np.array(Image.open(img_path).convert("RGB")))
    seg_map, prox_map, timings = get_engine().predict_seg_and_depth(img_rgb, use_amp=True)
    entry = {
        "image_rgb": img_rgb,
        "seg_map": seg_map,
        "prox_map": prox_map,
        "vision_timings": timings,
        "source_name": match.get("title", sample_id),
        "sample_id": sample_id,
    }
    _IMAGE_CACHE.put(cache_key, entry)
    return cache_key, entry


def _build_frame_response(
    cache_key: str,
    entry: Dict[str, object],
    params: ControllerParams,
    prev_state: Optional[Tuple[float, float, float]] = None,
) -> Dict[str, object]:
    t0 = time.perf_counter()
    img_rgb = entry["image_rgb"]
    seg_map = entry["seg_map"]
    prox_map = entry["prox_map"]

    ema: Optional[EMAState] = None
    if prev_state is not None:
        ema = EMAState(alpha=params.ema_alpha)
        ema.surge, ema.yaw, ema.heave = prev_state

    risk_map, cmd = compute_25d_control(seg_map, prox_map, params=params, ema_state=ema)
    baseline_2d = compute_2d_area_baseline(
        seg_map,
        stop_threshold=params.stop_threshold,
        avoid_threshold=params.avoid_threshold,
    )

    seg_overlay = render_segmentation_overlay(img_rgb, seg_map)
    depth_vis = render_depth_map(prox_map)
    risk_vis = render_risk_map(img_rgb, risk_map)
    hud_vis = render_hud_overlay(
        img_rgb,
        risk_map,
        cmd,
        stop_threshold=params.stop_threshold,
        avoid_threshold=params.avoid_threshold,
    )

    # Class composition percentage in the current frame
    counts = np.bincount(seg_map.ravel(), minlength=len(CLASS_CODES))
    total_px = max(1, int(counts.sum()))
    class_breakdown = [
        {
            "code": CLASS_CODES[i],
            "name": CLASS_NAMES[i],
            "pct": round(float(counts[i]) / total_px * 100.0, 1),
            "weight": float(RISK_WEIGHTS[i]),
            "color": "#{:02X}{:02X}{:02X}".format(*SEG_PALETTE_RGB[i].tolist()),
        }
        for i in range(len(CLASS_CODES))
        if counts[i] > 0
    ]
    class_breakdown.sort(key=lambda x: x["pct"], reverse=True)

    recompute_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "mode": "image",
        "cache_key": cache_key,
        "source_name": entry.get("source_name", "Uploaded Image"),
        "params": {
            "gamma": params.gamma,
            "stop_threshold": params.stop_threshold,
            "avoid_threshold": params.avoid_threshold,
            "ema_alpha": params.ema_alpha,
        },
        "command": cmd.to_dict(),
        "baseline_2d": baseline_2d,
        "class_breakdown": class_breakdown,
        "timings": {
            **entry["vision_timings"],
            "recompute_ms": recompute_ms,
        },
        "views": {
            "segmentation": _encode_jpeg_data_uri(seg_overlay),
            "depth": _encode_jpeg_data_uri(depth_vis),
            "risk": _encode_jpeg_data_uri(risk_vis),
            "hud": _encode_jpeg_data_uri(hud_vis),
        },
    }


def _evaluate_video_cache(cache_key: str, frames_entry: Dict[str, object], params: ControllerParams) -> Dict[str, object]:
    frames = frames_entry["frames"]
    ema = EMAState(alpha=params.ema_alpha)
    telemetry = []
    preview_frames = []

    for idx, f in enumerate(frames):
        risk_map, cmd = compute_25d_control(f["seg_map"], f["prox_map"], params=params, ema_state=ema)
        hud_vis = render_hud_overlay(
            f["image_rgb"],
            risk_map,
            cmd,
            stop_threshold=params.stop_threshold,
            avoid_threshold=params.avoid_threshold,
        )
        telemetry.append(
            {
                "frame": idx,
                "status": cmd.status,
                "raw_yaw": cmd.raw_yaw,
                "ema_yaw": cmd.yaw,
                "raw_surge": cmd.raw_surge,
                "ema_surge": cmd.surge,
                "raw_heave": cmd.raw_heave,
                "ema_heave": cmd.heave,
                "center_risk": cmd.center_risk,
            }
        )
        preview_frames.append(
            {
                "frame": idx,
                "command": cmd.to_dict(),
                "views": {
                    "segmentation": _encode_jpeg_data_uri(render_segmentation_overlay(f["image_rgb"], f["seg_map"])),
                    "depth": _encode_jpeg_data_uri(render_depth_map(f["prox_map"])),
                    "risk": _encode_jpeg_data_uri(render_risk_map(f["image_rgb"], risk_map)),
                    "hud": _encode_jpeg_data_uri(hud_vis),
                },
            }
        )

    last_frame = preview_frames[-1]
    return {
        "mode": "video",
        "cache_key": cache_key,
        "source_name": frames_entry["source_name"],
        "frame_count": len(preview_frames),
        "params": {
            "gamma": params.gamma,
            "stop_threshold": params.stop_threshold,
            "avoid_threshold": params.avoid_threshold,
            "ema_alpha": params.ema_alpha,
        },
        "command": last_frame["command"],
        "views": last_frame["views"],
        "frames": preview_frames,
        "telemetry": telemetry,
    }


@app.on_event("startup")
def _startup_preload() -> None:
    # Eagerly load dual models so first API request is instantaneous
    if CKPT_PATH.exists():
        get_engine()


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/health")
def api_health() -> Dict[str, object]:
    engine = get_engine()
    return {
        "status": "ok",
        "device": str(engine.device),
        "seg_model": engine.seg_model_name,
        "depth_model": engine.depth_estimator.model_name,
        "metrics_ready": METRICS_PATH.exists(),
        "samples_count": len(_load_catalog()),
    }


@app.get("/api/metrics")
def api_metrics() -> JSONResponse:
    if not METRICS_PATH.exists():
        raise HTTPException(status_code=404, detail="metrics.json not generated yet")
    data = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    # Include class palette colors so frontend stays strictly synchronized with backend
    data["palette"] = [
        {
            "id": i,
            "code": CLASS_CODES[i],
            "name": CLASS_NAMES_KO.get(CLASS_CODES[i], CLASS_NAMES[i]),
            "weight": float(RISK_WEIGHTS[i]),
            "color": "#{:02X}{:02X}{:02X}".format(*SEG_PALETTE_RGB[i].tolist()),
        }
        for i in range(len(CLASS_CODES))
    ]
    return JSONResponse(data)


@app.get("/api/samples")
def api_samples() -> Dict[str, object]:
    catalog = _load_catalog()
    out = []
    for item in catalog:
        out.append(
            {
                "id": item["id"],
                "stem": item["stem"],
                "title": item["title"],
                "tag": item["tag"],
                "default_status": item["default_status"],
                "baseline_2d_status": item["baseline_2d_status"],
                "center_risk": item["center_risk"],
                "thumb_url": f"/api/sample-thumb/{item['id']}",
            }
        )
    return {"samples": out}


@app.get("/api/sample-thumb/{sample_id}")
def api_sample_thumb(sample_id: str) -> FileResponse:
    catalog = _load_catalog()
    match = next((c for c in catalog if c["id"] == sample_id), None)
    if match is None:
        raise HTTPException(status_code=404, detail="Sample not found")
    img_path = Path(str(match["image_path"]))
    if not img_path.is_absolute():
        img_path = PROJECT_ROOT / img_path
    return FileResponse(img_path)


@app.get("/api/test-images")
def api_test_images(
    category: str = Query(default="all"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=12, ge=1, le=36),
) -> Dict[str, object]:
    """Return paginated SUIM TEST images (all 110 scenes) with category counts."""
    test_index = _get_test_index()
    all_stems = sorted(test_index.keys())

    counts: Dict[str, int] = {"all": len(all_stems), "d": 0, "f": 0, "w": 0, "n": 0}
    for s in all_stems:
        counts[_stem_category(s)] += 1

    if category != "all" and category in TEST_CATEGORY_LABELS:
        filtered = [s for s in all_stems if _stem_category(s) == category]
    else:
        filtered = all_stems

    total = len(filtered)
    total_pages = max(1, (total + page_size - 1) // page_size)
    page = min(page, total_pages)
    start = (page - 1) * page_size
    page_stems = filtered[start : start + page_size]

    items = [
        {
            "id": f"test:{s}",
            "stem": s,
            "title": s,
            "tag": TEST_CATEGORY_LABELS.get(_stem_category(s), "테스트 장면"),
            "category": _stem_category(s),
            "thumb_url": f"/api/test-thumb/{s}",
        }
        for s in page_stems
    ]
    return {
        "total": total,
        "total_all": len(all_stems),
        "page": page,
        "page_size": page_size,
        "total_pages": total_pages,
        "category": category,
        "counts": counts,
        "all_stems": filtered,
        "items": items,
    }


@app.get("/api/test-thumb/{stem}")
def api_test_thumb(stem: str) -> FileResponse:
    test_index = _get_test_index()
    if stem not in test_index:
        raise HTTPException(status_code=404, detail="Test image not found")
    return FileResponse(test_index[stem])


@app.get("/api/sequence-demo")
def api_sequence_demo(ema_alpha: float = Query(default=0.35, ge=0.05, le=1.0)) -> Dict[str, object]:
    """Return EMA-filtered sequence telemetry dynamically recomputed for any ema_alpha."""
    if not SEQ_DEMO_PATH.exists():
        raise HTTPException(status_code=404, detail="Sequence demo not found")
    data = json.loads(SEQ_DEMO_PATH.read_text(encoding="utf-8"))
    ema = EMAState(alpha=ema_alpha)
    frames_out = []
    raw_yaws, ema_yaws = [], []
    for f in data["frames"]:
        s, y, h = ema.update(float(f["raw_surge"]), float(f["raw_yaw"]), float(f["raw_heave"]), alpha=ema_alpha)
        raw_yaws.append(float(f["raw_yaw"]))
        ema_yaws.append(y)
        frames_out.append(
            {
                **f,
                "ema_surge": round(s, 3),
                "ema_yaw": round(y, 3),
                "ema_heave": round(h, 3),
            }
        )
    raw_j = float(np.mean(np.abs(np.diff(raw_yaws)))) if len(raw_yaws) > 1 else 0.0
    ema_j = float(np.mean(np.abs(np.diff(ema_yaws)))) if len(ema_yaws) > 1 else 0.0
    return {
        "ema_alpha": round(ema_alpha, 2),
        "raw_yaw_jitter": round(raw_j, 4),
        "ema_yaw_jitter": round(ema_j, 4),
        "jitter_reduction_pct": round((raw_j - ema_j) / max(raw_j, 1e-6) * 100.0, 1),
        "frames": frames_out,
    }


@app.post("/api/infer")
async def api_infer(
    sample_id: Optional[str] = Form(default=None),
    cache_key: Optional[str] = Form(default=None),
    gamma: float = Form(default=2.0),
    stop_threshold: float = Form(default=0.55),
    avoid_threshold: float = Form(default=0.28),
    ema_alpha: float = Form(default=0.35),
    prev_surge: Optional[float] = Form(default=None),
    prev_yaw: Optional[float] = Form(default=None),
    prev_heave: Optional[float] = Form(default=None),
    file: Optional[UploadFile] = File(default=None),
) -> JSONResponse:
    params = ControllerParams(
        gamma=float(np.clip(gamma, 0.5, 4.0)),
        stop_threshold=float(np.clip(stop_threshold, 0.15, 0.95)),
        avoid_threshold=float(np.clip(min(avoid_threshold, stop_threshold * 0.75), 0.10, 0.70)),
        ema_alpha=float(np.clip(ema_alpha, 0.05, 1.0)),
    )
    prev_state = (
        (float(prev_surge), float(prev_yaw), float(prev_heave))
        if prev_surge is not None and prev_yaw is not None and prev_heave is not None
        else None
    )

    # 1. File upload (Image or MP4)
    if file is not None:
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Empty uploaded file")
        filename = (file.filename or "upload").lower()
        digest = hashlib.sha256(raw_bytes).hexdigest()[:16]

        if filename.endswith((".mp4", ".mov", ".avi")):
            vkey = f"video:{digest}"
            cached_v = _VIDEO_CACHE.get(vkey)
            if cached_v is None:
                with tempfile.NamedTemporaryFile(suffix=".mp4", delete=True) as tmp:
                    tmp.write(raw_bytes)
                    tmp.flush()
                    cap = cv2.VideoCapture(tmp.name)
                    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
                    n_pick = min(14, max(1, total_frames))
                    pick_indices = set(np.linspace(0, max(0, total_frames - 1), n_pick, dtype=int).tolist())
                    extracted = []
                    idx = 0
                    while cap.isOpened():
                        ok, frame_bgr = cap.read()
                        if not ok:
                            break
                        if idx in pick_indices:
                            frame_rgb = _resize_for_display(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB), max_w=640)
                            seg_map, prox_map, _ = get_engine().predict_seg_and_depth(frame_rgb, use_amp=True)
                            extracted.append({"image_rgb": frame_rgb, "seg_map": seg_map, "prox_map": prox_map})
                        idx += 1
                    cap.release()
                if not extracted:
                    raise HTTPException(status_code=400, detail="Could not decode frames from uploaded video")
                cached_v = {"source_name": file.filename or "Uploaded Video", "frames": extracted}
                _VIDEO_CACHE.put(vkey, cached_v)
            return JSONResponse(_evaluate_video_cache(vkey, cached_v, params))

        # Image upload
        ikey = f"upload:{digest}"
        cached_i = _IMAGE_CACHE.get(ikey)
        if cached_i is None:
            try:
                pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Unsupported image file: {exc}") from exc
            img_rgb = _resize_for_display(np.array(pil_img))
            seg_map, prox_map, timings = get_engine().predict_seg_and_depth(img_rgb, use_amp=True)
            cached_i = {
                "image_rgb": img_rgb,
                "seg_map": seg_map,
                "prox_map": prox_map,
                "vision_timings": timings,
                "source_name": file.filename or "Uploaded Image",
            }
            _IMAGE_CACHE.put(ikey, cached_i)
        return JSONResponse(_build_frame_response(ikey, cached_i, params, prev_state=prev_state))

    # 2. Cached key recalculation (instant slider feedback)
    if cache_key:
        if cache_key.startswith("video:"):
            cached_v = _VIDEO_CACHE.get(cache_key)
            if cached_v is not None:
                return JSONResponse(_evaluate_video_cache(cache_key, cached_v, params))
        cached_i = _IMAGE_CACHE.get(cache_key)
        if cached_i is not None:
            return JSONResponse(_build_frame_response(cache_key, cached_i, params, prev_state=prev_state))

    # 3. Curated SUIM sample
    if sample_id is None:
        catalog = _load_catalog()
        if not catalog:
            raise HTTPException(status_code=400, detail="Provide sample_id or upload a file")
        sample_id = str(catalog[0]["id"])

    skey, entry = _get_or_infer_sample(sample_id)
    return JSONResponse(_build_frame_response(skey, entry, params, prev_state=prev_state))


if WEB_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")
