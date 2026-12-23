"""2024년 항만·해협 통합 해양안전 AI & 물류 관제 대시보드 (Clean Light UI v3) 생성기.

디자인 시스템:
  - 밝은 쿨그레이(#F6F8FB) + 순백 카드(#FFFFFF) + 딥 마린 네이비(#0F4C81) 단일 브랜드 컬러
  - 이모지 제거 및 미니멀 인라인 SVG 아이콘 적용
  - 카토그래픽 라이트 지도(밝은 육지 + 선명한 해안선 + 평온 연청색→앰버→코랄 위험도 스케일)
  - 실시간 A* 최단/안전 우회 항로 비교, 선종 프리셋, 80% 신뢰구간(P10~P90), 원자료 검산 탭 통합

실행:
  C:\\ocean-ai\\.venv\\Scripts\\python.exe C:\\ocean-ai\\work\\projects\\2026-12-22_maritime_safety_2024\\build_dashboard.py
"""

from __future__ import annotations

import base64
import json
import zlib
from pathlib import Path

import netCDF4 as nc
import numpy as np

OUT_DIR = Path(__file__).resolve().parent
DATA_DIR = OUT_DIR.parent.parent / "data" / "2026-12-22_maritime_safety_2024"
SST_PATH = OUT_DIR.parent.parent / "data" / "2026-12-21_sst_2024" / "sst.day.mean.2024.nc"
OUT_HTML = OUT_DIR / "maritime_safety_2024_dashboard.html"


def build_global_land_mask_025() -> dict:
    """0.25°(720×1440) 전 지구 고정밀 육지·해안선 비트마스크 추출 (약 14 KB)."""
    with nc.Dataset(SST_PATH, mode="r") as ds:
        m0 = ~np.ma.getmaskarray(ds.variables["sst"][0])
        m200 = ~np.ma.getmaskarray(ds.variables["sst"][200])
        ocean025 = (m0 | m200).astype(np.uint8)
    packed = np.packbits(ocean025.reshape(-1))
    b64 = base64.b64encode(zlib.compress(packed.tobytes(), level=9)).decode("ascii")
    print(f"  [0.25° 전 지구 해안선 마스크] {ocean025.shape[0]}×{ocean025.shape[1]} -> {len(b64)/1024:.1f} KB")
    return {"n_lat": int(ocean025.shape[0]), "n_lon": int(ocean025.shape[1]), "b64": b64}


def encode_and_compress(arr: np.ndarray, vmin: float, vmax: float, levels: int = 50) -> str:
    u8 = np.zeros(arr.shape, dtype=np.uint8)
    valid = ~np.isnan(arr)
    step = (vmax - vmin) / float(levels)
    q = np.round((arr[valid] - vmin) / step) + 1.0
    u8[valid] = np.clip(q, 1, levels + 1).astype(np.uint8)

    delta = u8.copy()
    if u8.shape[0] > 1:
        delta[1:] = ((u8[1:].astype(np.int16) - u8[:-1].astype(np.int16)) & 0xFF).astype(np.uint8)
    comp = zlib.compress(delta.tobytes(), level=9)
    return base64.b64encode(comp).decode("ascii")


def pack_grid_bundle(
    npz_path: Path,
    ai_pred_comp: np.ndarray,
    ai_days: np.ndarray,
    levels_risk: int = 50,
    stride: int = 1,
) -> dict:
    d = np.load(npz_path, allow_pickle=True)
    lat = [round(float(x), 3) for x in d["lat"][::stride]]
    lon = [round(float(x), 3) for x in d["lon"][::stride]]
    sst_sub = d["sst"][:, ::stride, ::stride]
    n_t, n_lat, n_lon = sst_sub.shape

    layers = {
        "composite": {
            "vmin": 0.0,
            "vmax": 100.0,
            "levels": levels_risk,
            "b64": encode_and_compress(d["composite_risk"][:, ::stride, ::stride], 0.0, 100.0, levels_risk),
        },
        "fog": {
            "vmin": 0.0,
            "vmax": 100.0,
            "levels": levels_risk,
            "b64": encode_and_compress(d["fog_risk"][:, ::stride, ::stride], 0.0, 100.0, levels_risk),
        },
        "wind_wave": {
            "vmin": 0.0,
            "vmax": 100.0,
            "levels": levels_risk,
            "b64": encode_and_compress(d["wind_wave_risk"][:, ::stride, ::stride], 0.0, 100.0, levels_risk),
        },
        "thermal_ice": {
            "vmin": 0.0,
            "vmax": 100.0,
            "levels": levels_risk,
            "b64": encode_and_compress(d["thermal_ice_risk"][:, ::stride, ::stride], 0.0, 100.0, levels_risk),
        },
        "sst": {
            "vmin": -2.0,
            "vmax": 34.0,
            "levels": 120,
            "b64": encode_and_compress(sst_sub, -2.0, 34.0, 120),
        },
        "dt": {
            "vmin": -16.0,
            "vmax": 16.0,
            "levels": 96,
            "b64": encode_and_compress(d["dt_air_sst"][:, ::stride, ::stride], -16.0, 16.0, 96),
        },
        "ai_pred": {
            "vmin": 0.0,
            "vmax": 100.0,
            "levels": levels_risk,
            "start_day": int(ai_days[0]),
            "n_days": int(len(ai_days)),
            "b64": encode_and_compress(ai_pred_comp[:, ::stride, ::stride], 0.0, 100.0, levels_risk),
        },
    }
    size_mb = sum(len(v["b64"]) for v in layers.values()) / (1024.0 * 1024.0)
    print(f"  [{npz_path.name}] {n_t}×{n_lat}×{n_lon} 압축 완료 -> base64 총 {size_mb:.2f} MB")
    return {
        "n_t": int(n_t),
        "n_lat": int(n_lat),
        "n_lon": int(n_lon),
        "lat": lat,
        "lon": lon,
        "layers": layers,
    }


def main() -> None:
    print("=== 대시보드 v3 (Clean Light UI) 패키징 시작 ===")
    ai_npz = np.load(DATA_DIR / "ai_grid_predictions_2024.npz")
    global_bundle = pack_grid_bundle(
        DATA_DIR / "maritime_global_1deg_2024.npz",
        ai_npz["global_t1_pred"][:, 2, :, :],
        ai_npz["global_t1_days"],
        levels_risk=40,
        stride=1,
    )
    korea_bundle = pack_grid_bundle(
        DATA_DIR / "maritime_korea_025deg_2024.npz",
        ai_npz["korea_t1_pred"][:, 2, :, :],
        ai_npz["korea_t1_days"],
        levels_risk=50,
        stride=1,
    )
    land_mask_025 = build_global_land_mask_025()

    ports_data = json.loads((OUT_DIR / "ports_aligned_2024.json").read_text(encoding="utf-8"))
    stats_data = json.loads((OUT_DIR / "maritime_stats_2024.json").read_text(encoding="utf-8"))
    ai_res = json.loads((OUT_DIR / "ai_model_results.json").read_text(encoding="utf-8"))
    verify_res = json.loads((OUT_DIR / "verification_report.json").read_text(encoding="utf-8"))

    payload = {
        "dates": ports_data["dates"],
        "ports": ports_data["ports"],
        "stats": {"global": stats_data["global"], "korea": stats_data["korea"]},
        "ai": ai_res,
        "verification": verify_res,
        "grids": {"global": global_bundle, "korea": korea_bundle},
        "land_mask_025": land_mask_025,
    }

    payload_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    html = HTML_TEMPLATE.replace("__PAYLOAD_JSON__", payload_json)
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"[DONE] 오프라인 대시보드 v3 생성 완료: {OUT_HTML} ({OUT_HTML.stat().st_size / 1e6:.2f} MB)")


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>2024 전 세계 해양안전 위험 예측 &amp; 안전 항로 대시보드 (해무 · 풍랑 · 해빙)</title>
<style>
  :root {
    color-scheme: light;
    --bg: #f5f7fa;
    --surface: #ffffff;
    --surface-sub: #f8fafc;
    --surface-track: #eef2f6;
    --border: #e2e8f0;
    --border-strong: #cbd5e1;
    --ink: #0f172a;
    --ink-2: #334155;
    --muted: #64748b;
    --brand: #0f4c81;
    --brand-hover: #0c3d68;
    --brand-soft: #eff6ff;
    --brand-border: #bfdbfe;
    --teal: #0d9488;
    --teal-soft: #f0fdfa;
    --amber: #d97706;
    --amber-soft: #fffbeb;
    --orange: #ea580c;
    --orange-soft: #fff7ed;
    --red: #dc2626;
    --red-soft: #fef2f2;
    --radius: 14px;
    --radius-sm: 8px;
    --shadow-sm: 0 1px 2px rgba(15, 23, 42, 0.05);
    --shadow: 0 1px 3px rgba(15, 23, 42, 0.04), 0 8px 24px rgba(15, 23, 42, 0.045);
  }

  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0;
    background: var(--bg);
    color: var(--ink);
    font-family: "Pretendard", "Malgun Gothic", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    font-size: 14px;
    line-height: 1.5;
    -webkit-font-smoothing: antialiased;
  }

  .app {
    max-width: 1680px;
    margin: 0 auto;
    padding: 20px 24px 56px;
    display: flex;
    flex-direction: column;
  }
  .app > header.topbar { order: 1; }
  .app.view-verify-first > .evidence-hub { order: 2; margin-top: 0; margin-bottom: 16px; }
  .app.view-verify-first > #analysisDeck { order: 3; margin-top: 0; margin-bottom: 18px; }
  .app.view-verify-first > #mapWorkspaceWrap { order: 4; }
  .app.view-map-first > #mapWorkspaceWrap { order: 2; }
  .app.view-map-first > .evidence-hub { order: 3; margin-top: 18px; margin-bottom: 14px; }
  .app.view-map-first > #analysisDeck { order: 4; margin-top: 0; margin-bottom: 0; }

  .evidence-hub {
    margin-bottom: 16px;
    padding: 16px 18px;
  }
  .ev-head {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-bottom: 12px;
  }
  .ev-head h2 { margin: 0; font-size: 1.02rem; font-weight: 800; color: var(--ink); }
  .ev-grid {
    display: grid;
    grid-template-columns: repeat(6, minmax(0, 1fr));
    gap: 10px;
  }
  @media (max-width: 1380px) { .ev-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); } }
  @media (max-width: 780px) { .ev-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
  .ev-card {
    background: var(--surface-sub);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 11px 12px;
    cursor: pointer;
    transition: border-color 0.15s, box-shadow 0.15s, transform 0.15s;
    display: flex;
    flex-direction: column;
    gap: 5px;
  }
  .ev-card:hover {
    border-color: var(--brand);
    box-shadow: 0 4px 14px rgba(15, 76, 129, 0.08);
    transform: translateY(-1px);
  }
  .ev-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    font-size: 0.72rem;
    font-weight: 700;
    color: var(--muted);
  }
  .ev-val {
    font-size: 1.02rem;
    font-weight: 800;
    color: var(--ink);
    letter-spacing: -0.02em;
    font-variant-numeric: tabular-nums;
  }
  .ev-desc {
    font-size: 0.74rem;
    color: var(--ink-2);
    line-height: 1.42;
  }
  .proof-chart-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 12px;
    margin-bottom: 16px;
  }
  @media (max-width: 1200px) { .proof-chart-grid { grid-template-columns: 1fr; } }
  .proof-chart-card {
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 14px;
    background: #fff;
  }
  .proof-chart-card h4 {
    margin: 0 0 4px;
    font-size: 0.86rem;
    color: var(--ink);
  }
  .proof-chart-card canvas {
    width: 100%;
    height: auto;
    display: block;
    margin-top: 6px;
  }

  /* Top Navigation Header */
  header.topbar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    margin-bottom: 18px;
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 12px;
  }
  .brand-mark {
    width: 38px;
    height: 38px;
    border-radius: 10px;
    background: var(--brand);
    color: #fff;
    display: grid;
    place-items: center;
    box-shadow: 0 4px 12px rgba(15, 76, 129, 0.22);
    flex-shrink: 0;
  }
  .brand h1 {
    margin: 0;
    font-size: 1.24rem;
    font-weight: 800;
    letter-spacing: -0.025em;
    color: var(--ink);
  }
  .brand p {
    margin: 2px 0 0;
    font-size: 0.81rem;
    color: var(--ink-2);
    max-width: 760px;
  }
  .brand-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-top: 6px;
  }
  .brand-pill {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    padding: 2px 8px;
    border-radius: 999px;
    background: var(--surface);
    border: 1px solid var(--border);
    font-size: 0.72rem;
    color: var(--ink-2);
  }
  .brand-pill strong { color: var(--brand); }

  .side-col {
    display: flex;
    flex-direction: column;
    gap: 16px;
    height: 100%;
  }
  .formula-card {
    padding: 20px 22px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }
  .formula-card h2 { margin: 0; font-size: 1.06rem; font-weight: 800; color: var(--ink); }
  .calc-loc {
    font-size: 0.90rem;
    color: var(--brand);
    font-weight: 700;
    margin: 6px 0 14px;
  }
  .calc-bars { display: flex; flex-direction: column; gap: 13px; margin-bottom: 16px; }
  .calc-item { display: flex; flex-direction: column; gap: 6px; }
  .calc-item-top {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    font-size: 0.88rem;
    font-weight: 700;
    color: var(--ink);
  }
  .calc-item-sub { font-size: 0.78rem; font-weight: 500; color: var(--muted); }
  .calc-track {
    height: 12px;
    border-radius: 999px;
    background: var(--surface-track);
    overflow: hidden;
  }
  .calc-fill { height: 100%; border-radius: 999px; transition: width 0.2s ease; }
  .calc-sum-box {
    padding: 14px 16px;
    border-radius: 11px;
    background: var(--brand-soft);
    border: 1px solid var(--brand-border);
    font-size: 0.86rem;
    color: var(--ink-2);
    display: flex;
    flex-direction: column;
    gap: 6px;
    font-variant-numeric: tabular-nums;
  }
  .calc-sum-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  .calc-total {
    margin-top: 6px;
    padding-top: 9px;
    border-top: 1px dashed var(--brand-border);
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 1.06rem;
    font-weight: 800;
    color: var(--ink);
  }
  .port-panel {
    flex: 1;
    display: flex;
    flex-direction: column;
  }
  .port-panel .port-inspector {
    flex: 1;
    display: flex;
    flex-direction: column;
  }
  .header-right {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 16px;
  }
  .metric-strip {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 11px;
    padding: 6px 6px;
    box-shadow: var(--shadow-sm);
  }
  .metric-item {
    padding: 2px 14px;
    display: flex;
    flex-direction: column;
    border-right: 1px solid var(--border);
  }
  .metric-item:last-child { border-right: none; }
  .metric-item span { font-size: 0.71rem; color: var(--muted); font-weight: 500; }
  .metric-item strong { font-size: 0.88rem; color: var(--ink); font-weight: 700; font-variant-numeric: tabular-nums; }
  .metric-item strong.good { color: var(--teal); }

  /* Segmented Controls & Buttons */
  .seg {
    display: inline-flex;
    align-items: center;
    background: var(--surface-track);
    border-radius: 9px;
    padding: 3px;
    gap: 2px;
  }
  button.btn {
    appearance: none;
    background: transparent;
    color: var(--ink-2);
    border: none;
    border-radius: 7px;
    padding: 6px 12px;
    font-size: 0.8rem;
    font-weight: 600;
    font-family: inherit;
    cursor: pointer;
    transition: background 0.15s, color 0.15s, box-shadow 0.15s;
    white-space: nowrap;
  }
  button.btn:hover { color: var(--ink); background: rgba(255, 255, 255, 0.55); }
  button.btn.active {
    background: var(--surface);
    color: var(--brand);
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.10);
  }
  button.btn.outline {
    background: var(--surface);
    border: 1px solid var(--border);
    color: var(--ink-2);
    box-shadow: var(--shadow-sm);
  }
  button.btn.outline:hover { border-color: var(--border-strong); color: var(--ink); }
  button.btn.primary {
    background: var(--brand);
    color: #fff;
  }
  button.btn.primary:hover { background: var(--brand-hover); }
  button.btn:focus-visible, select:focus-visible, input:focus-visible {
    outline: 2px solid var(--brand);
    outline-offset: 2px;
  }
  select.sel {
    background: var(--surface);
    color: var(--ink);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 6px 10px;
    font-size: 0.8rem;
    font-weight: 500;
    font-family: inherit;
    cursor: pointer;
    box-shadow: var(--shadow-sm);
  }

  /* Slim Control Strip */
  .control-strip {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 10px 14px;
    margin-bottom: 16px;
    box-shadow: var(--shadow-sm);
  }
  .control-group {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
  }
  .ctrl-label {
    font-size: 0.74rem;
    font-weight: 700;
    color: var(--muted);
    letter-spacing: -0.01em;
  }
  .divider-v {
    width: 1px;
    height: 22px;
    background: var(--border);
    margin: 0 2px;
  }

  /* Main 2-Column Workspace */
  .workspace {
    display: grid;
    grid-template-columns: minmax(0, 1.85fr) minmax(380px, 1fr);
    gap: 18px;
    align-items: stretch;
  }
  @media (max-width: 1200px) {
    .workspace { grid-template-columns: 1fr; }
  }

  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 18px 20px;
    box-shadow: var(--shadow);
  }
  .card-head {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-bottom: 12px;
  }
  .card-head h2 {
    margin: 0;
    font-size: 1.02rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--ink);
  }
  .muted { font-size: 0.79rem; color: var(--muted); }

  /* Map Container */
  .ai-notice {
    display: none;
    background: var(--brand-soft);
    border: 1px solid var(--brand-border);
    color: #1e3a5f;
    border-radius: 9px;
    padding: 9px 13px;
    font-size: 0.8rem;
    margin-bottom: 12px;
  }
  .ai-notice.show { display: block; }

  .map-stage {
    position: relative;
    width: 100%;
    background: #dbe6f0;
    border: 1px solid var(--border);
    border-radius: 11px;
    overflow: hidden;
  }
  #mapCanvas {
    display: block;
    width: 100%;
    height: auto;
    cursor: grab;
    touch-action: none;
    user-select: none;
  }
  #mapCanvas.dragging { cursor: grabbing; }
  .map-zoom-ctl {
    position: absolute;
    top: 10px;
    right: 10px;
    z-index: 20;
    display: inline-flex;
    align-items: center;
    gap: 4px;
    padding: 4px 6px;
    background: rgba(255, 255, 255, 0.92);
    border: 1px solid var(--border-strong);
    border-radius: 9px;
    box-shadow: 0 6px 18px rgba(15, 23, 42, 0.10);
    backdrop-filter: blur(6px);
  }
  .map-zoom-ctl button {
    border: 1px solid var(--border);
    background: #fff;
    color: var(--ink);
    border-radius: 6px;
    padding: 3px 8px;
    font-size: 0.76rem;
    font-weight: 700;
    cursor: pointer;
    line-height: 1.2;
  }
  .map-zoom-ctl button:hover { background: var(--surface-sub); border-color: var(--brand); color: var(--brand); }
  .map-zoom-readout {
    font-size: 0.74rem;
    font-weight: 700;
    color: var(--brand);
    font-variant-numeric: tabular-nums;
    min-width: 36px;
    text-align: center;
  }
  .map-pan-hint {
    position: absolute;
    right: 10px;
    bottom: 8px;
    z-index: 15;
    pointer-events: none;
    padding: 3px 8px;
    border-radius: 6px;
    background: rgba(255, 255, 255, 0.84);
    border: 1px solid rgba(148, 163, 184, 0.4);
    color: var(--ink-2);
    font-size: 0.70rem;
    font-weight: 600;
  }
  #mapTooltip {
    position: absolute;
    pointer-events: none;
    display: none;
    z-index: 30;
    background: rgba(255, 255, 255, 0.96);
    border: 1px solid var(--border-strong);
    border-radius: 10px;
    padding: 10px 12px;
    font-size: 0.78rem;
    color: var(--ink);
    min-width: 215px;
    box-shadow: 0 12px 28px rgba(15, 23, 42, 0.14);
    backdrop-filter: blur(8px);
  }

  /* Integrated Windy-style Timeline inside Map Card */
  .timeline-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
    margin-top: 12px;
    padding: 10px 12px;
    background: var(--surface-sub);
    border: 1px solid var(--border);
    border-radius: 10px;
  }
  .date-readout {
    font-size: 0.96rem;
    font-weight: 800;
    color: var(--brand);
    font-variant-numeric: tabular-nums;
    min-width: 98px;
    text-align: center;
  }
  input[type="range"].slider {
    flex: 1 1 120px;
    min-width: 110px;
    accent-color: var(--brand);
    cursor: pointer;
    height: 5px;
  }
  .month-pills {
    display: flex;
    flex-wrap: nowrap;
    gap: 1px;
  }
  .month-pills button {
    padding: 3px 5px;
    font-size: 0.72rem;
    font-weight: 600;
    color: var(--muted);
    background: transparent;
    border: none;
    border-radius: 5px;
    cursor: pointer;
  }
  .month-pills button:hover { background: var(--surface-track); color: var(--ink); }
  .month-pills button.active-m { background: var(--brand); color: #fff; }

  .legend-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-top: 10px;
    font-size: 0.77rem;
    color: var(--muted);
  }
  .colorbar-wrap {
    display: flex;
    align-items: center;
    gap: 8px;
  }
  #colorbarCanvas {
    border-radius: 4px;
    border: 1px solid var(--border);
  }

  /* A* Detour Route Card */
  .route-card {
    margin-top: 16px;
  }
  .route-header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-bottom: 12px;
  }
  .route-controls {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
  }
  .tradeoff-strip {
    background: var(--teal-soft);
    border: 1px solid #99f6e4;
    color: #115e59;
    border-radius: 9px;
    padding: 9px 13px;
    font-size: 0.81rem;
    margin-bottom: 12px;
  }
  .tradeoff-strip.warn {
    background: var(--amber-soft);
    border-color: #fde68a;
    color: #92400e;
  }
  .kpi-grid-5 {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(130px, 1fr));
    gap: 10px;
    margin-bottom: 12px;
  }
  .stat-cell {
    background: var(--surface-sub);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 9px 11px;
  }
  .stat-cell .k { font-size: 0.73rem; color: var(--muted); font-weight: 500; }
  .stat-cell .v { font-size: 1.02rem; font-weight: 800; color: var(--ink); margin-top: 2px; font-variant-numeric: tabular-nums; }
  .stat-cell .s { font-size: 0.72rem; color: var(--muted); margin-top: 1px; }
  #routeCanvas {
    width: 100%;
    height: 104px;
    display: block;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 9px;
  }

  /* Right Inspector: 18 Ports */
  .port-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 6px;
    max-height: 290px;
    overflow-y: auto;
    padding-right: 4px;
    margin-bottom: 14px;
  }
  .port-item {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    background: var(--surface-sub);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 7px 10px;
    cursor: pointer;
    font-size: 0.8rem;
    font-weight: 500;
    color: var(--ink-2);
    font-family: inherit;
    text-align: left;
    transition: all 0.14s ease;
  }
  .port-item:hover { background: var(--surface-track); color: var(--ink); }
  .port-item.active {
    background: var(--brand-soft);
    border-color: var(--brand);
    color: var(--brand);
    font-weight: 700;
  }
  .port-name-wrap {
    display: flex;
    align-items: center;
    gap: 6px;
    min-width: 0;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    flex-shrink: 0;
  }

  .badge {
    display: inline-flex;
    align-items: center;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 0.73rem;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
  }
  .lvl-safe { background: var(--teal-soft); color: #0f766e; border: 1px solid #99f6e4; }
  .lvl-mod  { background: var(--amber-soft); color: #b45309; border: 1px solid #fde68a; }
  .lvl-high { background: var(--orange-soft); color: #c2410c; border: 1px solid #fed7aa; }
  .lvl-ext  { background: var(--red-soft); color: #b91c1c; border: 1px solid #fecaca; }

  .port-inspector {
    border-top: 1px solid var(--border);
    padding-top: 14px;
  }
  .port-hero {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 10px;
    margin-bottom: 10px;
  }
  .port-hero h3 { margin: 0; font-size: 1.04rem; font-weight: 800; color: var(--ink); }
  .port-kpis {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 8px;
    margin-bottom: 10px;
  }
  .ai-callout {
    background: var(--brand-soft);
    border: 1px solid var(--brand-border);
    border-radius: 9px;
    padding: 9px 12px;
    font-size: 0.78rem;
    color: #1e3a5f;
    margin-bottom: 12px;
  }
  #portChartCanvas {
    width: 100%;
    height: 210px;
    display: block;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 9px;
    cursor: pointer;
  }

  /* Bottom Section with Clean Underline Tabs */
  .deck { margin-top: 18px; }
  .underline-tabs {
    display: flex;
    flex-wrap: wrap;
    gap: 4px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 16px;
  }
  .u-tab {
    appearance: none;
    background: transparent;
    border: none;
    border-bottom: 2px solid transparent;
    padding: 9px 14px;
    font-size: 0.85rem;
    font-weight: 600;
    color: var(--muted);
    font-family: inherit;
    cursor: pointer;
    margin-bottom: -1px;
    transition: color 0.14s, border-color 0.14s;
  }
  .u-tab:hover { color: var(--ink); }
  .u-tab.active {
    color: var(--brand);
    border-bottom-color: var(--brand);
    font-weight: 700;
  }
  .tab-pane { display: none; }
  .tab-pane.active { display: block; }

  .two-col {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 16px;
  }
  @media (max-width: 1060px) {
    .two-col { grid-template-columns: 1fr; }
  }
  .sub-box {
    background: var(--surface-sub);
    border: 1px solid var(--border);
    border-radius: 11px;
    padding: 14px 16px;
  }
  .sub-box h3 {
    margin: 0 0 8px;
    font-size: 0.92rem;
    font-weight: 700;
    color: var(--ink);
  }

  table.tbl {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.81rem;
    font-variant-numeric: tabular-nums;
    background: var(--surface);
    border-radius: 8px;
    overflow: hidden;
  }
  table.tbl th, table.tbl td {
    padding: 9px 11px;
    border-bottom: 1px solid var(--border);
    text-align: right;
  }
  table.tbl th:first-child, table.tbl td:first-child,
  table.tbl th:nth-child(2), table.tbl td:nth-child(2) {
    text-align: left;
  }
  table.tbl th {
    background: var(--surface-sub);
    color: var(--muted);
    font-weight: 700;
    font-size: 0.75rem;
  }
  table.tbl tr:last-child td { border-bottom: none; }
  table.tbl tr.clickable:hover { background: var(--brand-soft); cursor: pointer; }
  .good-txt { color: var(--teal); font-weight: 700; }
  .warn-txt { color: var(--orange); font-weight: 700; }

  .gt-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(290px, 1fr));
    gap: 12px;
    margin-bottom: 16px;
  }
  .gt-card {
    background: var(--surface-sub);
    border: 1px solid var(--border);
    border-radius: 11px;
    padding: 13px 15px;
    cursor: pointer;
    transition: border-color 0.15s, box-shadow 0.15s, transform 0.15s;
  }
  .gt-card:hover {
    border-color: var(--brand);
    box-shadow: 0 4px 14px rgba(15, 76, 129, 0.08);
    transform: translateY(-1px);
  }
  .gt-card h4 { margin: 6px 0 6px; font-size: 0.9rem; color: var(--ink); }
  .gt-card p { margin: 4px 0; font-size: 0.78rem; color: var(--ink-2); }

  .scope-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
    gap: 10px;
    margin-top: 12px;
  }
  .scope-item {
    background: var(--surface-sub);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 14px;
    font-size: 0.8rem;
  }
  .scope-item strong { color: var(--brand); display: block; margin-bottom: 4px; }

  #timelineCanvas, #monthlyCanvas {
    width: 100%;
    height: 224px;
    display: block;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 9px;
    cursor: pointer;
  }

  .loading-overlay {
    position: fixed;
    inset: 0;
    background: rgba(245, 247, 250, 0.96);
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 12px;
    z-index: 999;
    font-size: 0.92rem;
    color: var(--ink-2);
  }
  .spinner {
    width: 30px; height: 30px;
    border: 3px solid var(--border);
    border-top-color: var(--brand);
    border-radius: 50%;
    animation: spin 0.75s linear infinite;
  }
  @keyframes spin { to { transform: rotate(360deg); } }
</style>
</head>
<body>
<div id="loadingOverlay" class="loading-overlay" role="status" aria-live="polite">
  <div class="spinner"></div>
  <div id="loadingText">2024 해양안전 격자 및 AI 예측 데이터를 복원하는 중...</div>
</div>

<div class="app view-map-first" id="appRoot">
  <!-- Clean Top Header -->
  <header class="topbar">
    <div class="brand">
      <div class="brand-mark" aria-hidden="true">
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">
          <circle cx="12" cy="5" r="2.5"></circle>
          <line x1="12" y1="7.5" x2="12" y2="21"></line>
          <path d="M5 12H2a10 10 0 0 0 20 0h-3"></path>
        </svg>
      </div>
      <div>
        <h1>2024 전 세계 해양안전 위험 지도</h1>
        <p>바다의 안개·파도·얼음 위험을 0~100점으로 보여 주고 안전한 항로를 찾습니다.</p>
      </div>
    </div>

    <div class="header-right">
      <div class="metric-strip" id="headerKpis"></div>
      <div class="seg" role="group" aria-label="화면 구성 전환">
        <button class="btn active" data-layout="map">지도 관제 우선</button>
        <button class="btn" data-layout="verify">검증·해석 우선</button>
      </div>
      <div class="seg" role="group" aria-label="해상도 뷰 전환">
        <button class="btn active" data-mode="global">전 지구 (Global)</button>
        <button class="btn" data-mode="korea">한반도 0.25°</button>
      </div>
    </div>
  </header>

  <!-- Always-Visible Executive Data Verification & Interpretation Strip -->
  <section class="card evidence-hub" id="evidenceHub" aria-label="핵심 데이터 검증 및 해석 요약">
    <div class="ev-head">
      <div>
        <h2>데이터 신뢰도 검증 · 해석 핵심 결론 한눈에 보기</h2>
        <div class="muted">원자료 직접 검산, 0%·결측 분모 점검, 좌표 이동 재시험, CPU·GPU 추론 대조 결과입니다. (카드 클릭 시 상세 표·차트로 이동)</div>
      </div>
      <span class="badge lvl-safe" id="evOverallBadge">원자료·분모·교차검산 완료</span>
    </div>
    <div class="ev-grid" id="evidenceCards"></div>
    <div style="margin-top:10px;padding:8px 12px;border-radius:8px;background:#fffbeb;border:1px solid #fde68a;color:#92400e;font-size:0.79rem;line-height:1.48;">
      <strong>해석 범위 주의:</strong> 해무 점수(<code>fog_risk</code>)는 해기차(<code>T_air − SST</code>)·상대습도·풍속 기반의 <strong>발생 가능 위험 지수</strong>이지 실제 기상청 시정(km) 관측이나 안개 발생 여부가 아니며, 항만 좌표 0.25° 이동 시 목포·인천 1·2위 순위가 바뀔 수 있어 권역 단위로 해석합니다.
    </div>
  </section>

  <!-- Interactive Map & Port Workspace Wrapper -->
  <div id="mapWorkspaceWrap">
  <!-- Unified Slim Control Strip -->
  <section class="control-strip" aria-label="선종 및 지도 레이어 선택">
    <div class="control-group">
      <span class="ctrl-label">선종 프리셋</span>
      <div class="seg" role="group" aria-label="선종별 리스크 기준">
        <button class="btn" data-vessel="small_fishing">소형 어선</button>
        <button class="btn" data-vessel="coastal_ferry">연안 여객선</button>
        <button class="btn active" data-vessel="standard">표준 종합</button>
        <button class="btn" data-vessel="large_container">대형 컨테이너선</button>
      </div>

      <span class="divider-v" aria-hidden="true"></span>

      <span class="ctrl-label">레이어</span>
      <div class="seg" role="group" aria-label="지도 레이어">
        <button class="btn active" data-layer="composite">종합 위험</button>
        <button class="btn" data-layer="fog">해무</button>
        <button class="btn" data-layer="wind_wave">풍랑·강풍</button>
        <button class="btn" data-layer="thermal_ice">수온·해빙</button>
        <button class="btn" data-layer="sst">SST</button>
        <button class="btn" data-layer="dt">해기차</button>
        <button class="btn" data-layer="ai_pred">AI 예측(Q4)</button>
        <button class="btn" data-layer="ai_err">AI 오차(Q4)</button>
      </div>
    </div>

    <div class="control-group">
      <div id="globalControls" style="display:none;align-items:center;gap:6px;">
        <div class="seg" role="group" aria-label="전구 중심">
          <button class="btn active" data-center="pacific">태평양</button>
          <button class="btn" data-center="atlantic">대서양</button>
        </div>
        <select id="presetSelect" class="sel" aria-label="해역 확대 프리셋">
          <option value="world">전 지구 전체</option>
          <option value="korea">한반도·동북아</option>
          <option value="malacca">말라카·인도양</option>
          <option value="suez">수에즈·호르무즈</option>
          <option value="europe">유럽·도버·북해</option>
          <option value="panama">파나마·미주</option>
          <option value="goodhope">희망봉·남대양</option>
          <option value="arctic">북극항로·베링해협</option>
        </select>
      </div>
      <button class="btn outline" id="smoothToggleBtn">보간: 부드럽게</button>
    </div>
  </section>

  <!-- Main 2-Column Workspace -->
  <main class="workspace">
    <!-- Left Column -->
    <div>
      <section class="card">
        <div class="card-head">
          <div>
            <h2 id="mapTitle">한반도·동북아 0.25° · 종합 해양안전 위험</h2>
            <div class="muted" id="vesselDescText"></div>
          </div>
          <span class="muted" id="mapStatsText" style="font-weight:600;color:var(--ink-2);"></span>
        </div>

        <div id="aiBanner" class="ai-notice"></div>

        <div class="map-stage">
          <canvas id="mapCanvas" width="1600" height="860"></canvas>
          <div class="map-zoom-ctl" role="group" aria-label="지도 확대 축소">
            <button type="button" id="zoomInBtn" title="확대">+</button>
            <button type="button" id="zoomOutBtn" title="축소">−</button>
            <span class="map-zoom-readout" id="zoomReadout">1.0×</span>
            <button type="button" id="zoomResetBtn" title="기본 시야로 초기화">초기화</button>
          </div>
          <div class="map-pan-hint">드래그 이동 · 휠 확대/축소 · 더블클릭 확대</div>
          <div id="mapTooltip"></div>
        </div>

        <!-- Integrated Timeline Bar -->
        <div class="timeline-bar">
          <div class="date-readout" id="dateBadge">2024-07-09</div>
          <button class="btn outline" id="prevDayBtn" aria-label="이전 날짜" style="padding:5px 9px;">◀</button>
          <button class="btn primary" id="playBtn" style="padding:5px 12px;">재생</button>
          <button class="btn outline" id="nextDayBtn" aria-label="다음 날짜" style="padding:5px 9px;">▶</button>
          <select id="speedSelect" class="sel" aria-label="재생 속도" style="padding:4px 7px;">
            <option value="220">1x</option>
            <option value="90" selected>2.5x</option>
            <option value="35">6x</option>
          </select>
          <input type="range" id="daySlider" class="slider" min="0" max="365" value="190" aria-label="날짜 슬라이더" />
          <div class="month-pills" id="monthPills"></div>
          <button class="btn outline" id="q4JumpBtn" style="color:var(--brand);border-color:var(--brand-border);padding:4px 9px;">Q4 검증</button>
        </div>

        <div class="legend-row">
          <div class="colorbar-wrap">
            <span id="legendMin">0</span>
            <canvas id="colorbarCanvas" width="210" height="10"></canvas>
            <span id="legendMax">100</span>
            <span id="legendUnit"></span>
          </div>
          <div id="thresholdLegend"></div>
        </div>
      </section>

      <!-- A* Risk-Avoidance Route Card -->
      <section class="card route-card">
        <div class="route-header">
          <div class="route-controls">
            <h2 style="margin:0;font-size:1.0rem;">A* 위험 회피 우회 항로 탐색</h2>
            <select id="routeStart" class="sel" aria-label="출발항"></select>
            <span class="muted">→</span>
            <select id="routeEnd" class="sel" aria-label="도착항"></select>
            <select id="detourStrength" class="sel" aria-label="우회 회피 강도">
              <option value="1.5">회피 강도: 약함</option>
              <option value="3.5" selected>회피 강도: 균형</option>
              <option value="7.0">회피 강도: 안전 최우선</option>
            </select>
            <label class="muted" style="display:inline-flex;align-items:center;gap:5px;cursor:pointer;">
              <input type="checkbox" id="showRouteCheck" checked /> 지도에 표시
            </label>
          </div>
          <span class="muted">┄ 최단 해상 항로 &nbsp;·&nbsp; <span style="color:#0d9488;font-weight:700;">━ A* 안전 우회</span></span>
        </div>

        <div id="routeTradeoffBanner" class="tradeoff-strip"></div>
        <div class="kpi-grid-5" id="routeMetrics"></div>
        <canvas id="routeCanvas" width="940" height="104"></canvas>
      </section>
    </div>

    <!-- Right Column: Risk Formula Guide + Port Inspector -->
    <aside class="side-col">
      <section class="card formula-card" aria-label="선택 위치 위험 계산">
        <div class="card-head" style="margin-bottom:2px;">
          <h2>선택 위치 위험 계산</h2>
          <span class="badge lvl-safe" id="calcRiskBadge">정상</span>
        </div>
        <div class="calc-loc" id="calcLocationTitle">목포·진도 해역 · 2024-07-09</div>
        <div class="calc-bars" id="calcBars"></div>
        <div class="calc-sum-box" id="calcSumBox"></div>
        <div class="muted" style="margin-top:8px;font-size:0.75rem;">지도 바다나 항만을 클릭하면 그 위치의 점수가 바로 계산됩니다.</div>
      </section>

      <section class="card port-panel">
      <div class="card-head">
        <h2>주요 항만·초크포인트 (18)</h2>
        <div class="seg" role="group" aria-label="항만 권역 필터">
          <button class="btn active" data-pfilter="all">전체</button>
          <button class="btn" data-pfilter="korea">한반도</button>
          <button class="btn" data-pfilter="global">글로벌</button>
        </div>
      </div>

      <div class="port-grid" id="portList"></div>

      <div class="port-inspector">
        <div class="port-hero">
          <div>
            <h3 id="portName">목포·진도 해역</h3>
            <div class="muted" id="portDesc"></div>
          </div>
          <span id="portRiskBadge" class="badge lvl-safe">정상</span>
        </div>

        <div class="port-kpis" id="portKpis"></div>
        <div class="ai-callout" id="portAiBox"></div>

        <div class="card-head" style="margin:6px 0 8px;">
          <span class="muted">366일 추이 (그래프 클릭 시 날짜 이동)</span>
          <div class="seg">
            <button class="btn active" data-pchart="wave">파고 + AI 구간</button>
            <button class="btn" data-pchart="risk">위험도 분해</button>
          </div>
        </div>
        <canvas id="portChartCanvas" width="520" height="240" style="margin-top:auto;"></canvas>
      </div>
      </section>
    </aside>
  </main>
  </div>

  <!-- Analytical & Verification Deck (Default Tab = Data Verification & Interpretation) -->
  <section class="card deck" id="analysisDeck">
    <div class="underline-tabs" role="tablist">
      <button class="u-tab active" role="tab" data-tab="auditTab">데이터 검증 · 해석 종합</button>
      <button class="u-tab" role="tab" data-tab="gtTab">2024 실제 사례 대조 &amp; TOP 10</button>
      <button class="u-tab" role="tab" data-tab="aiTab">AI v2 성능 검증 &amp; 오차 진단</button>
      <button class="u-tab" role="tab" data-tab="trendTab">2024년 연간·월별 추이</button>
    </div>

    <!-- Tab 1 (Default Active): Verification & Interpretation -->
    <div id="auditTab" class="tab-pane active">
      <div class="proof-chart-grid">
        <div class="proof-chart-card" id="proofQaCard">
          <h4>① 0% vs 결측(255/NaN) 집계 왜곡 비교</h4>
          <div class="muted" id="qaChartSub">무빙 바다 0%를 분모에 포함하고 육지(255/NaN)만 제외해야 정확합니다.</div>
          <canvas id="qaBiasCanvas" width="480" height="205"></canvas>
        </div>
        <div class="proof-chart-card" id="proofShiftCard">
          <h4>② 조건 1개 변경 재시험: 0.25°(~25 km) 이동 전후</h4>
          <div class="muted">서쪽 외해 1칸 이동 시 목포(22→15일)와 인천(15→20일) 1·2위 역전 발견</div>
          <canvas id="shiftCompareCanvas" width="480" height="205"></canvas>
        </div>
        <div class="proof-chart-card" id="proofBusanCard">
          <h4>③ 부산 앞바다 5년(2020~2024) 장기 수온 맥락</h4>
          <div class="muted" id="busan5yrChartSub">2024년은 2020~23 평균 대비 +0.70°C, 고수온 53일(6.5배)</div>
          <canvas id="busan5yrCanvas" width="480" height="205"></canvas>
        </div>
      </div>

      <div class="sub-box" id="secRawAudit" style="margin-bottom:16px;">
        <h3>원자료(NetCDF + Open-Meteo 원본) 직접 수식 검산 — 3개 대표 사례</h3>
        <div class="muted" style="margin-bottom:10px;">중간 산출물을 거치지 않고 원본 .nc 및 JSON에서 직접 추출한 값으로 수식을 재계산해 대시보드 값과 대조했습니다. (행 클릭 시 지도로 이동)</div>
        <div style="overflow-x:auto;border:1px solid var(--border);border-radius:9px;">
          <table class="tbl" id="rawAuditTable"></table>
        </div>
      </div>

      <div class="two-col" id="secAggShift">
        <div class="sub-box">
          <h3>집계 단위·분모(0 vs NaN)·결측 교집합(common) 검증</h3>
          <div id="aggPolicyBox" class="muted" style="margin-bottom:8px;line-height:1.55;"></div>
          <div style="overflow-x:auto;border:1px solid var(--border);border-radius:9px;">
            <table class="tbl" id="aggAuditTable"></table>
          </div>
        </div>
        <div class="sub-box">
          <h3>조건 1개 변경 재시험 — 항만 좌표 인접 0.25° (~25 km) 이동</h3>
          <div class="muted" style="margin-bottom:8px;">수온·해빙 격자를 인접 외해 바다 칸(0.25°)으로 1칸 옮겼을 때 1D 고위험 일수와 항만 순위 유지 여부를 확인했습니다.</div>
          <div style="overflow-x:auto;border:1px solid var(--border);border-radius:9px;">
            <table class="tbl" id="spatialShiftTable"></table>
          </div>
        </div>
      </div>

      <div class="sub-box" id="secCpuGpu" style="margin-top:16px;">
        <h3>CPU vs CUDA(RTX 5060) 동일 입력 추론 대조 검증 (08장)</h3>
        <div id="cpuGpuMeta" class="muted" style="margin-bottom:8px;"></div>
        <div style="overflow-x:auto;border:1px solid var(--border);border-radius:9px;">
          <table class="tbl" id="cpuGpuTable"></table>
        </div>
      </div>

      <div class="sub-box" id="secDay02Cross" style="margin-top:16px;">
        <h3>2일차 원자료 교차검산 — NOAA/NSIDC G02202 V6 북극 해빙 &amp; 부산 앞바다 5년(2020~2024) OISST</h3>
        <div class="muted" style="margin-bottom:12px;">수업 2일차 원본 NetCDF(NSIDC 북반구 25 km 극투영 · 부산 5년 1,827일)를 대시보드 OISST 2024와 직접 대조했습니다.</div>
        <div class="two-col">
          <div style="border:1px solid var(--border);border-radius:9px;padding:12px;background:#fff;">
            <div style="font-weight:700;font-size:0.86rem;margin-bottom:6px;">북극 해빙 원본 검산 (NSIDC G02202 V6 vs 대시보드 OISST)</div>
            <div id="nsidcSummaryBox" class="muted" style="margin-bottom:8px;line-height:1.55;"></div>
            <div style="overflow-x:auto;border:1px solid var(--border);border-radius:8px;">
              <table class="tbl" id="nsidcCrossTable"></table>
            </div>
          </div>
          <div style="border:1px solid var(--border);border-radius:9px;padding:12px;background:#fff;">
            <div style="font-weight:700;font-size:0.86rem;margin-bottom:6px;">부산 앞바다 5년(2020~2024) 장기 수온 표 &amp; 시간·공간 검산</div>
            <div id="busan5yrSummaryBox" class="muted" style="margin-bottom:8px;line-height:1.55;"></div>
            <div style="overflow-x:auto;border:1px solid var(--border);border-radius:8px;">
              <table class="tbl" id="busan5yrTable"></table>
            </div>
          </div>
        </div>
      </div>

      <div class="two-col" style="margin-top:16px;">
        <div class="sub-box">
          <h3>선종별 리스크 프리셋 민감도 (항만 1D 시계열 고위험 일수, 최대 366일)</h3>
          <div style="border:1px solid var(--border);border-radius:9px;overflow:hidden;">
            <table class="tbl" id="vesselSensTable"></table>
          </div>
        </div>
        <div class="sub-box">
          <h3>경보 임계값(45~65점) 변화에 따른 항만 1D 고위험 일수</h3>
          <div style="border:1px solid var(--border);border-radius:9px;overflow:hidden;">
            <table class="tbl" id="threshSensTable"></table>
          </div>
        </div>
      </div>

      <h3 style="margin:16px 0 4px;font-size:0.93rem;">첫 결론의 적용 범위 및 한계</h3>
      <div class="scope-grid" id="scopeGrid"></div>
    </div>

    <!-- Tab 2 -->
    <div id="gtTab" class="tab-pane">
      <div class="muted" style="margin-bottom:10px;">2024년 실제 기상청 풍랑·해무특보 및 여객선 통제 기록 4건과 모델 탐지 결과를 대조했습니다. 카드를 클릭하면 해당 날짜·항만으로 바로 이동합니다.</div>
      <div class="gt-grid" id="gtGrid"></div>
      <div class="two-col">
        <div class="sub-box">
          <h3>한반도·동북아 0.25° 고위험 TOP 10</h3>
          <div style="border:1px solid var(--border);border-radius:9px;overflow:hidden;">
            <table class="tbl" id="koreaTopTable"></table>
          </div>
        </div>
        <div class="sub-box">
          <h3>전 지구 고위험 TOP 10</h3>
          <div style="border:1px solid var(--border);border-radius:9px;overflow:hidden;">
            <table class="tbl" id="globalTopTable"></table>
          </div>
        </div>
      </div>
    </div>

    <!-- Tab 3 -->
    <div id="aiTab" class="tab-pane">
      <div class="muted" style="margin-bottom:10px;" id="aiMetaDesc"></div>
      <div style="overflow-x:auto;margin-bottom:16px;border:1px solid var(--border);border-radius:10px;">
        <table class="tbl" id="aiMetricsTable"></table>
      </div>
      <div class="sub-box">
        <h3>한반도 0.25° U-Net v2 — Q4 오차 상위 5일 물리적 원인 진단 (행 클릭 시 AI 오차지도 이동)</h3>
        <div class="muted" style="margin-bottom:10px;">전일 대비 기압변화(ΔSLP)·수온변화(ΔSST)·해안선 거리 피처 추가로 한반도 RMSE를 개선(8.84 → 8.66)했으며, 잔여 오차가 큰 날짜의 물리적 원인을 진단했습니다.</div>
        <div style="overflow-x:auto;border:1px solid var(--border);border-radius:9px;">
          <table class="tbl" id="koreaErrorTable"></table>
        </div>
      </div>
    </div>

    <!-- Tab 4 -->
    <div id="trendTab" class="tab-pane">
      <div class="two-col">
        <div class="sub-box">
          <h3 id="trendTitle">366일 일별 평균 위험도 &amp; 경계 해역 비율(%)</h3>
          <canvas id="timelineCanvas" width="840" height="224"></canvas>
        </div>
        <div class="sub-box">
          <h3>월별 위험 요인 분해 (해무 · 풍랑 · 수온/해빙)</h3>
          <canvas id="monthlyCanvas" width="840" height="224"></canvas>
        </div>
      </div>
    </div>
  </section>
</div>

<script>
const PAYLOAD = __PAYLOAD_JSON__;
const VESSELS = PAYLOAD.verification.vessel_presets;
const PORT_MAP = Object.fromEntries(PAYLOAD.ports.map(p => [p.id, p]));
const Q4_START = PAYLOAD.grids.global.layers.ai_pred.start_day;
const Q4_END = Q4_START + PAYLOAD.grids.global.layers.ai_pred.n_days - 1;

// ============================================================
// 1. Decompression (Delta mod 256 + zlib -> Uint8Array)
// ============================================================
async function inflateBase64(b64) {
  const binStr = atob(b64);
  const bytes = new Uint8Array(binStr.length);
  for (let i = 0; i < binStr.length; i++) bytes[i] = binStr.charCodeAt(i);
  const ds = new DecompressionStream("deflate");
  const writer = ds.writable.getWriter();
  writer.write(bytes);
  writer.close();
  const reader = ds.readable.getReader();
  const chunks = [];
  let total = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    total += value.length;
  }
  const out = new Uint8Array(total);
  let off = 0;
  for (const c of chunks) { out.set(c, off); off += c.length; }
  return out;
}

async function decodeLayer(layerMeta, nT, nLat, nLon) {
  const out = await inflateBase64(layerMeta.b64);
  const frameSize = nLat * nLon;
  const frames = layerMeta.n_days || nT;
  for (let t = 1; t < frames; t++) {
    const prev = (t - 1) * frameSize;
    const cur = t * frameSize;
    for (let i = 0; i < frameSize; i++) {
      out[cur + i] = (out[prev + i] + out[cur + i]) & 0xFF;
    }
  }
  return out;
}

const landMaskCanvas = document.createElement("canvas");
async function buildLandMask025() {
  const lm = PAYLOAD.land_mask_025;
  if (!lm) return;
  const packed = await inflateBase64(lm.b64);
  const H = lm.n_lat, W = lm.n_lon;
  const isSea = new Uint8Array(H * W);
  for (let i = 0; i < H * W; i++) {
    isSea[i] = (packed[i >> 3] >> (7 - (i & 7))) & 1;
  }
  landMaskCanvas.width = W;
  landMaskCanvas.height = H;
  const lctx = landMaskCanvas.getContext("2d");
  const img = lctx.createImageData(W, H);
  const px = img.data;
  for (let iy = 0; iy < H; iy++) {
    const rowY = H - 1 - iy;
    for (let ix = 0; ix < W; ix++) {
      const idx = iy * W + ix;
      if (isSea[idx]) continue; // 바다는 투명(alpha=0)
      const pIdx = (rowY * W + ix) * 4;
      const touchesSea =
        (iy > 0 && isSea[(iy - 1) * W + ix]) ||
        (iy < H - 1 && isSea[(iy + 1) * W + ix]) ||
        isSea[iy * W + ((ix - 1 + W) % W)] ||
        isSea[iy * W + ((ix + 1) % W)];
      if (touchesSea) {
        px[pIdx] = 124; px[pIdx + 1] = 143; px[pIdx + 2] = 166; px[pIdx + 3] = 255;
      } else {
        px[pIdx] = 236; px[pIdx + 1] = 240; px[pIdx + 2] = 245; px[pIdx + 3] = 255;
      }
    }
  }
  lctx.putImageData(img, 0, 0);
}

// ============================================================
// 2. Refined Cartographic Color Scales (Light Maritime Atlas)
// ============================================================
function lerpColor(stops, t) {
  const x = Math.max(0, Math.min(1, t));
  const sc = x * (stops.length - 1);
  const idx = Math.min(stops.length - 2, Math.floor(sc));
  const f = sc - idx;
  const a = stops[idx], b = stops[idx + 1];
  return [
    Math.round(a[0] + (b[0] - a[0]) * f),
    Math.round(a[1] + (b[1] - a[1]) * f),
    Math.round(a[2] + (b[2] - a[2]) * f),
  ];
}

// 평온할 때는 차분한 연청색 바다, 위험해질수록 앰버 -> 코랄 -> 크림슨
const PALETTES = {
  risk: [
    [232, 243, 250], [186, 220, 238], [134, 197, 212],
    [245, 216, 134], [240, 144, 72], [214, 69, 65], [140, 29, 44]
  ],
  fog: [
    [237, 245, 250], [191, 218, 234], [125, 173, 206],
    [78, 128, 174], [52, 84, 136], [34, 52, 94]
  ],
  wind: [
    [236, 245, 252], [176, 212, 238], [94, 162, 214],
    [45, 108, 180], [198, 92, 54], [168, 32, 46]
  ],
  thermal: [
    [236, 245, 250], [156, 212, 234], [244, 218, 136],
    [236, 132, 64], [196, 52, 52], [128, 24, 38]
  ],
  sst: [
    [35, 76, 150], [58, 134, 204], [122, 198, 218],
    [238, 244, 216], [247, 198, 114], [228, 106, 62], [162, 24, 42]
  ],
  diverging: [
    [37, 99, 235], [147, 197, 253], [248, 250, 252], [251, 146, 60], [220, 38, 38]
  ],
};
const LUTS = Object.fromEntries(Object.entries(PALETTES).map(([k, stops]) => {
  const lut = new Uint8ClampedArray(256 * 3);
  for (let i = 0; i < 256; i++) {
    const [r, g, b] = lerpColor(stops, i / 255);
    lut[i*3] = r; lut[i*3+1] = g; lut[i*3+2] = b;
  }
  return [k, lut];
}));

const LAYER_META = {
  composite:   { label: "종합 해양안전 위험", unit: "선종 반영 위험지수 (0–100)", lut: "risk", min: 0, max: 100 },
  fog:         { label: "해무 위험 지수 (SST−기온)", unit: "해무 위험 (0–100)", lut: "fog", min: 0, max: 100 },
  wind_wave:   { label: "강풍·풍랑·저기압 위험", unit: "풍랑 위험 (0–100)", lut: "wind", min: 0, max: 100 },
  thermal_ice: { label: "고수온·해빙·착빙 위험", unit: "열·결빙 위험 (0–100)", lut: "thermal", min: 0, max: 100 },
  sst:         { label: "해수면 온도 (OISST)", unit: "°C", lut: "sst", min: -2, max: 34 },
  dt:          { label: "해기차 (T_air − SST)", unit: "°C (+이류무 / −증발무)", lut: "diverging", min: -12, max: 12 },
  ai_pred:     { label: "AI 익일 예측 종합위험 (Q4)", unit: "U-Net v2 예측 (0–100)", lut: "risk", min: 0, max: 100 },
  ai_err:      { label: "AI 예측 오차 (예측 − 실제, Q4)", unit: "오차 (-25 ~ +25)", lut: "diverging", min: -25, max: 25 },
};

const GLOBAL_PRESETS = {
  world:    { name: "전 지구", latMin: -85, latMax: 85, lonMin: 0, lonMax: 360, center: null },
  korea:    { name: "한반도·동북아", latMin: 20, latMax: 52, lonMin: 112, lonMax: 150, center: "pacific" },
  malacca:  { name: "말라카·인도양", latMin: -15, latMax: 28, lonMin: 70, lonMax: 128, center: "pacific" },
  suez:     { name: "수에즈·호르무즈", latMin: 5, latMax: 40, lonMin: 25, lonMax: 72, center: "atlantic" },
  europe:   { name: "유럽·도버·북해", latMin: 35, latMax: 68, lonMin: -18, lonMax: 32, center: "atlantic" },
  panama:   { name: "파나마·미주", latMin: -10, latMax: 48, lonMin: -135, lonMax: -60, center: "atlantic" },
  goodhope: { name: "희망봉·남대양", latMin: -52, latMax: -15, lonMin: -5, lonMax: 50, center: "atlantic" },
  arctic:   { name: "북극항로·베링해협", latMin: 48, latMax: 84, lonMin: 135, lonMax: 235, center: "pacific" },
};

const STATE = {
  mode: "korea",
  center: "pacific",
  preset: "world",
  vessel: "standard",
  layer: "composite",
  day: 190,
  smooth: true,
  playing: false,
  timer: null,
  portFilter: "all",
  selectedPortId: "mokpo",
  selectedSpot: null,
  portChartMode: "wave",
  routeStart: "busan",
  routeEnd: "incheon",
  detourStrength: 3.5,
  showRoute: true,
  decoded: { global: {}, korea: {} },
  view: { global: null, korea: null },
  viewBounds: { latMin: 22, latMax: 52, lonMin: 112, lonMax: 147 },
  lastRoutes: null,
};

function currentVessel() { return VESSELS[STATE.vessel]; }

function composeVesselRisk(fog, sea, therm, vesselObj) {
  if (fog === null || sea === null || therm === null) return null;
  const seaAdj = Math.min(100, sea * vesselObj.wave_scale);
  const mx = Math.max(fog, seaAdj, therm);
  const wa = vesselObj.w_fog * fog + vesselObj.w_sea * seaAdj + vesselObj.w_therm * therm;
  return Math.min(100, 0.55 * mx + 0.45 * wa);
}

function portVesselRiskAt(portObj, day) {
  const s = portObj.series;
  return composeVesselRisk(s.fog_risk[day] ?? 0, s.sea_risk[day] ?? 0, s.thermal_ice_risk[day] ?? 0, currentVessel());
}

function riskLevelInfo(val) {
  const th = currentVessel().alert_threshold;
  if (val == null || Number.isNaN(val)) return { label: "N/A", cls: "lvl-safe", color: "#94a3b8" };
  if (val >= th + 20) return { label: "심각", cls: "lvl-ext", color: "#dc2626" };
  if (val >= th)      return { label: "경계", cls: "lvl-high", color: "#ea580c" };
  if (val >= th - 18) return { label: "주의", cls: "lvl-mod", color: "#d97706" };
  return { label: "정상", cls: "lvl-safe", color: "#0d9488" };
}

function decodeVal(gridKey, layerKey, day, iy, ix) {
  const g = PAYLOAD.grids[gridKey];
  const meta = g.layers[layerKey];
  const buf = STATE.decoded[gridKey][layerKey];
  if (!buf) return null;
  let t = day;
  if (layerKey === "ai_pred") {
    t = day - meta.start_day;
    if (t < 0 || t >= meta.n_days) return null;
  }
  const q = buf[t * g.n_lat * g.n_lon + iy * g.n_lon + ix];
  if (q === 0) return null;
  return meta.vmin + (q - 1) * (meta.vmax - meta.vmin) / meta.levels;
}

function getVesselCompositeCell(gridKey, day, iy, ix) {
  if (STATE.vessel === "standard") return decodeVal(gridKey, "composite", day, iy, ix);
  const f = decodeVal(gridKey, "fog", day, iy, ix);
  if (f === null) return null;
  const w = decodeVal(gridKey, "wind_wave", day, iy, ix);
  const ti = decodeVal(gridKey, "thermal_ice", day, iy, ix);
  return composeVesselRisk(f, w, ti, currentVessel());
}

// ============================================================
// 3. Ocean Grid A* Pathfinder (Shortest vs Risk-Avoidance Detour)
// ============================================================
class MinHeap {
  constructor() { this.a = []; }
  push(node) {
    this.a.push(node);
    let i = this.a.length - 1;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (this.a[p][0] <= this.a[i][0]) break;
      [this.a[p], this.a[i]] = [this.a[i], this.a[p]];
      i = p;
    }
  }
  pop() {
    const top = this.a[0];
    const last = this.a.pop();
    if (this.a.length > 0) {
      this.a[0] = last;
      let i = 0, n = this.a.length;
      while (true) {
        let l = i * 2 + 1, r = l + 1, sm = i;
        if (l < n && this.a[l][0] < this.a[sm][0]) sm = l;
        if (r < n && this.a[r][0] < this.a[sm][0]) sm = r;
        if (sm === i) break;
        [this.a[i], this.a[sm]] = [this.a[sm], this.a[i]];
        i = sm;
      }
    }
    return top;
  }
  get size() { return this.a.length; }
}

function haversineKm(lat1, lon1, lat2, lon2) {
  const R = 6371.0;
  const dLat = (lat2 - lat1) * Math.PI / 180;
  let dLonDeg = lon2 - lon1;
  if (dLonDeg > 180) dLonDeg -= 360;
  if (dLonDeg < -180) dLonDeg += 360;
  const dLon = dLonDeg * Math.PI / 180;
  const a = Math.sin(dLat / 2) ** 2 + Math.cos(lat1 * Math.PI / 180) * Math.cos(lat2 * Math.PI / 180) * Math.sin(dLon / 2) ** 2;
  return 2 * R * Math.asin(Math.min(1, Math.sqrt(a)));
}

function snapToOceanGrid(gridKey, lat, lonDeg, day) {
  const g = PAYLOAD.grids[gridKey];
  const lon360 = ((lonDeg % 360) + 360) % 360;
  const iy0 = Math.max(0, Math.min(g.n_lat - 1, Math.round((lat - g.lat[0]) / (g.lat[g.n_lat - 1] - g.lat[0]) * (g.n_lat - 1))));
  const ix0 = gridKey === "global"
    ? Math.max(0, Math.min(g.n_lon - 1, Math.floor((lon360 / 360) * g.n_lon) % g.n_lon))
    : Math.max(0, Math.min(g.n_lon - 1, Math.round((lon360 - g.lon[0]) / (g.lon[g.n_lon - 1] - g.lon[0]) * (g.n_lon - 1))));

  if (decodeVal(gridKey, "composite", day, iy0, ix0) !== null) return [iy0, ix0];
  for (let r = 1; r <= 6; r++) {
    for (let dy = -r; dy <= r; dy++) {
      const y = iy0 + dy;
      if (y < 0 || y >= g.n_lat) continue;
      for (let dx = -r; dx <= r; dx++) {
        let x = ix0 + dx;
        if (gridKey === "global") x = (x + g.n_lon) % g.n_lon;
        else if (x < 0 || x >= g.n_lon) continue;
        if (decodeVal(gridKey, "composite", day, y, x) !== null) return [y, x];
      }
    }
  }
  return [iy0, ix0];
}

function runOceanAStar(gridKey, startPort, endPort, day, riskWeight) {
  const g = PAYLOAD.grids[gridKey];
  const H = g.n_lat, W = g.n_lon, wrapX = (gridKey === "global"), N = H * W;
  const th = currentVessel().alert_threshold;

  const riskMap = new Float32Array(N);
  for (let iy = 0; iy < H; iy++) {
    for (let ix = 0; ix < W; ix++) {
      const v = getVesselCompositeCell(gridKey, day, iy, ix);
      riskMap[iy * W + ix] = v === null ? -1 : v;
    }
  }

  const [sy, sx] = snapToOceanGrid(gridKey, startPort.lat, startPort.lon, day);
  const [ey, ex] = snapToOceanGrid(gridKey, endPort.lat, endPort.lon, day);
  const startId = sy * W + sx, goalId = ey * W + ex;
  const goalLat = g.lat[ey], goalLon = g.lon[ex];

  const dist = new Float32Array(N).fill(1e15);
  const prev = new Int32Array(N).fill(-1);
  const closed = new Uint8Array(N);
  const heap = new MinHeap();
  dist[startId] = 0;
  heap.push([haversineKm(g.lat[sy], g.lon[sx], goalLat, goalLon), startId]);

  const dirs = [[-1,0],[1,0],[0,-1],[0,1],[-1,-1],[-1,1],[1,-1],[1,1]];

  while (heap.size > 0) {
    const [, cur] = heap.pop();
    if (closed[cur]) continue;
    closed[cur] = 1;
    if (cur === goalId) break;

    const cy = Math.floor(cur / W), cx = cur % W;
    const cLat = g.lat[cy], cLon = g.lon[cx], baseG = dist[cur];

    for (let k = 0; k < 8; k++) {
      const ny = cy + dirs[k][0];
      if (ny < 0 || ny >= H) continue;
      let nx = cx + dirs[k][1];
      if (wrapX) nx = (nx + W) % W;
      else if (nx < 0 || nx >= W) continue;

      const nid = ny * W + nx;
      if (closed[nid]) continue;
      const rVal = riskMap[nid];
      if (rVal < 0) continue;

      const stepKm = haversineKm(cLat, cLon, g.lat[ny], g.lon[nx]);
      let mult = 1.0;
      if (riskWeight > 0) {
        const norm = rVal / 100.0;
        const overTh = rVal >= th ? 1.8 * ((rVal - th) / (100 - th + 1)) : 0;
        mult = 1.0 + riskWeight * (norm * norm * 1.4 + overTh);
      }
      const ng = baseG + stepKm * mult;
      if (ng < dist[nid]) {
        dist[nid] = ng;
        prev[nid] = cur;
        heap.push([ng + haversineKm(g.lat[ny], g.lon[nx], goalLat, goalLon), nid]);
      }
    }
  }

  if (prev[goalId] === -1 && goalId !== startId) return null;
  const path = [];
  let cur = goalId;
  while (cur !== -1) {
    const y = Math.floor(cur / W), x = cur % W;
    path.push({ iy: y, ix: x, lat: g.lat[y], lon: g.lon[x], risk: riskMap[cur] });
    if (cur === startId) break;
    cur = prev[cur];
  }
  path.reverse();

  let totalKm = 0;
  for (let i = 1; i < path.length; i++) totalKm += haversineKm(path[i-1].lat, path[i-1].lon, path[i].lat, path[i].lon);
  const risks = path.map(p => p.risk);
  return {
    path, totalKm,
    avgRisk: risks.reduce((a, b) => a + b, 0) / risks.length,
    maxRisk: Math.max(...risks),
    highPct: risks.filter(r => r >= th).length / risks.length * 100,
  };
}

function computeDualRoutes() {
  const pA = PORT_MAP[STATE.routeStart], pB = PORT_MAP[STATE.routeEnd];
  if (!pA || !pB || pA.id === pB.id) { STATE.lastRoutes = null; return; }
  const gKey = (STATE.mode === "korea" && pA.region === "korea" && pB.region === "korea") ? "korea" : "global";
  STATE.lastRoutes = {
    gKey, pA, pB,
    shortest: runOceanAStar(gKey, pA, pB, STATE.day, 0.0),
    safe: runOceanAStar(gKey, pA, pB, STATE.day, STATE.detourStrength),
  };
}

// ============================================================
// 4. Clean Cartographic Light Map Rendering
// ============================================================
const offCanvas = document.createElement("canvas");
const offCtx = offCanvas.getContext("2d");
let offCache = { key: null, validCount: 0, sumVal: 0, highCount: 0 };
const koreaInlayCanvas = document.createElement("canvas");
const koreaInlayCtx = koreaInlayCanvas.getContext("2d");
let koreaInlayCacheKey = null;

function renderOceanFieldToCanvas(targetCanvas, targetCtx, gridKey, layerKey, day, th) {
  const g = PAYLOAD.grids[gridKey];
  const nLat = g.n_lat, nLon = g.n_lon;
  const lInfo = LAYER_META[layerKey];
  const lut = LUTS[lInfo.lut];
  const wrapLon = gridKey === "global";

  targetCanvas.width = nLon;
  targetCanvas.height = nLat;
  const img = targetCtx.createImageData(nLon, nLat);
  const px = img.data;
  const isOcean = new Uint8Array(nLat * nLon);
  const valBuf = new Float32Array(nLat * nLon);
  let validCount = 0, sumVal = 0, highCount = 0;

  for (let iy = 0; iy < nLat; iy++) {
    for (let ix = 0; ix < nLon; ix++) {
      const cellIdx = iy * nLon + ix;
      let val = null;
      if (layerKey === "composite") val = getVesselCompositeCell(gridKey, day, iy, ix);
      else if (layerKey === "ai_err") {
        const pred = decodeVal(gridKey, "ai_pred", day, iy, ix);
        const obs = decodeVal(gridKey, "composite", day, iy, ix);
        if (pred !== null && obs !== null) val = pred - obs;
      } else val = decodeVal(gridKey, layerKey, day, iy, ix);

      if (val !== null) {
        isOcean[cellIdx] = 1; valBuf[cellIdx] = val;
        validCount++; sumVal += val;
        if (val >= th) highCount++;
      } else if (decodeVal(gridKey, "composite", day, iy, ix) !== null) {
        isOcean[cellIdx] = 2;
      }
    }
  }

  // 연안 보간 시 육지 회색 번짐 방지: 3회 인접 바다 색상 확장(dilation) 후 상단에 0.25° 고정밀 육지 마스크 덮기
  const filled = new Uint8Array(nLat * nLon);
  for (let iy = 0; iy < nLat; iy++) {
    const rowY = nLat - 1 - iy;
    for (let ix = 0; ix < nLon; ix++) {
      const cellIdx = iy * nLon + ix;
      const pIdx = (rowY * nLon + ix) * 4;
      const st = isOcean[cellIdx];
      if (st === 1) {
        const norm = Math.max(0, Math.min(1, (valBuf[cellIdx] - lInfo.min) / (lInfo.max - lInfo.min)));
        const ci = Math.round(norm * 255) * 3;
        px[pIdx] = lut[ci]; px[pIdx+1] = lut[ci+1]; px[pIdx+2] = lut[ci+2]; px[pIdx+3] = 255;
        filled[cellIdx] = 1;
      } else if (st === 2) {
        px[pIdx] = 226; px[pIdx+1] = 236; px[pIdx+2] = 245; px[pIdx+3] = 255;
        filled[cellIdx] = 1;
      } else {
        px[pIdx] = 236; px[pIdx+1] = 240; px[pIdx+2] = 245; px[pIdx+3] = 255;
      }
    }
  }
  const dirs4 = [[-1, 0], [1, 0], [0, -1], [0, 1]];
  for (let pass = 0; pass < 3; pass++) {
    const prevFilled = filled.slice();
    const prevPx = new Uint8ClampedArray(px);
    for (let iy = 0; iy < nLat; iy++) {
      const rowY = nLat - 1 - iy;
      for (let ix = 0; ix < nLon; ix++) {
        const idx = iy * nLon + ix;
        if (prevFilled[idx]) continue;
        let r = 0, gg = 0, b = 0, cnt = 0;
        for (const [dy, dx] of dirs4) {
          const ny = iy + dy;
          if (ny < 0 || ny >= nLat) continue;
          let nx = ix + dx;
          if (wrapLon) nx = (nx + nLon) % nLon;
          else if (nx < 0 || nx >= nLon) continue;
          const nIdx = ny * nLon + nx;
          if (prevFilled[nIdx]) {
            const np = ((nLat - 1 - ny) * nLon + nx) * 4;
            r += prevPx[np]; gg += prevPx[np + 1]; b += prevPx[np + 2]; cnt++;
          }
        }
        if (cnt > 0) {
          const pIdx = (rowY * nLon + ix) * 4;
          px[pIdx] = Math.round(r / cnt);
          px[pIdx + 1] = Math.round(gg / cnt);
          px[pIdx + 2] = Math.round(b / cnt);
          px[pIdx + 3] = 255;
          filled[idx] = 1;
        }
      }
    }
  }
  targetCtx.putImageData(img, 0, 0);
  return { validCount, sumVal, highCount };
}

function getFullExtent(mode) {
  if (mode === "korea") {
    const g = PAYLOAD.grids.korea;
    return { latMin: g.lat[0], latMax: g.lat[g.n_lat - 1], lonMin: g.lon[0], lonMax: g.lon[g.n_lon - 1],
             latSpan: g.lat[g.n_lat - 1] - g.lat[0], lonSpan: g.lon[g.n_lon - 1] - g.lon[0] };
  }
  return { latMin: -85, latMax: 85, lonMin: 0, lonMax: 360, latSpan: 170, lonSpan: 360 };
}

function getDefaultBounds(mode) {
  if (mode === "korea") {
    const f = getFullExtent("korea");
    return { latMin: f.latMin, latMax: f.latMax, lonMin: f.lonMin, lonMax: f.lonMax };
  }
  const pr = GLOBAL_PRESETS[STATE.preset] || GLOBAL_PRESETS.world;
  if (STATE.preset === "world") {
    return STATE.center === "pacific"
      ? { latMin: -85, latMax: 85, lonMin: 0, lonMax: 360 }
      : { latMin: -85, latMax: 85, lonMin: -180, lonMax: 180 };
  }
  return { latMin: pr.latMin, latMax: pr.latMax, lonMin: pr.lonMin, lonMax: pr.lonMax };
}

function clampBounds(mode, b) {
  const f = getFullExtent(mode);
  const minLonSpan = mode === "global" ? 12 : 3.5;
  const minLatSpan = mode === "global" ? 6 : 3.0;
  let lonSpan = Math.max(minLonSpan, Math.min(f.lonSpan, b.lonMax - b.lonMin));
  let latSpan = Math.max(minLatSpan, Math.min(f.latSpan, b.latMax - b.latMin));

  let latMin = b.latMin, latMax = latMin + latSpan;
  if (latMin < f.latMin) { latMin = f.latMin; latMax = latMin + latSpan; }
  if (latMax > f.latMax) { latMax = f.latMax; latMin = latMax - latSpan; }

  let lonMin = b.lonMin, lonMax = lonMin + lonSpan;
  if (mode === "korea") {
    if (lonMin < f.lonMin) { lonMin = f.lonMin; lonMax = lonMin + lonSpan; }
    if (lonMax > f.lonMax) { lonMax = f.lonMax; lonMin = lonMax - lonSpan; }
  } else {
    while (lonMin < -180) { lonMin += 360; lonMax += 360; }
    while (lonMin >= 360) { lonMin -= 360; lonMax -= 360; }
  }
  return { latMin, latMax, lonMin, lonMax };
}

function getViewBounds() {
  if (!STATE.view[STATE.mode]) STATE.view[STATE.mode] = clampBounds(STATE.mode, getDefaultBounds(STATE.mode));
  return STATE.view[STATE.mode];
}

function resetView() {
  STATE.view[STATE.mode] = clampBounds(STATE.mode, getDefaultBounds(STATE.mode));
  renderMap();
}

function zoomAt(rx, ry, factor) {
  const mode = STATE.mode;
  const b = getViewBounds();
  const f = getFullExtent(mode);
  const curLonSpan = b.lonMax - b.lonMin;
  const curLatSpan = b.latMax - b.latMin;
  const minLonSpan = mode === "global" ? 12 : 3.5;
  const minLatSpan = mode === "global" ? 6 : 3.0;
  const maxFactor = Math.min(f.lonSpan / curLonSpan, f.latSpan / curLatSpan);
  const minFactor = Math.max(minLonSpan / curLonSpan, minLatSpan / curLatSpan);
  const eff = Math.max(minFactor, Math.min(maxFactor, factor));
  if (Math.abs(eff - 1.0) < 1e-4) return;

  const newLonSpan = curLonSpan * eff;
  const newLatSpan = curLatSpan * eff;
  const cLon = b.lonMin + rx * curLonSpan;
  const cLat = b.latMax - ry * curLatSpan;
  STATE.view[mode] = clampBounds(mode, {
    lonMin: cLon - rx * newLonSpan,
    lonMax: cLon + (1 - rx) * newLonSpan,
    latMin: cLat - (1 - ry) * newLatSpan,
    latMax: cLat + ry * newLatSpan,
  });
  renderMap();
}

function lonToViewX(lonDeg, bounds, width) {
  let l = lonDeg;
  if (STATE.mode === "global") {
    const mid = (bounds.lonMin + bounds.lonMax) * 0.5;
    l = lonDeg + 360 * Math.round((mid - lonDeg) / 360);
  } else {
    l = ((lonDeg % 360) + 360) % 360;
  }
  return ((l - bounds.lonMin) / (bounds.lonMax - bounds.lonMin)) * width;
}

function formatLonLabel(lonDeg) {
  let l = ((lonDeg % 360) + 540) % 360 - 180;
  if (Math.abs(l) < 0.05) return "0°";
  if (Math.abs(Math.abs(l) - 180) < 0.05) return "180°";
  const absStr = Number.isInteger(Math.round(l * 10) / 10) ? String(Math.round(Math.abs(l))) : Math.abs(l).toFixed(1);
  return l < 0 ? `${absStr}°W` : `${absStr}°E`;
}

function latToViewY(latDeg, bounds, height) {
  return ((bounds.latMax - latDeg) / (bounds.latMax - bounds.latMin)) * height;
}

function renderMap() {
  const canvas = document.getElementById("mapCanvas");
  const targetH = STATE.mode === "korea" ? 920 : 780;
  if (canvas.height !== targetH) canvas.height = targetH;
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  const gridKey = STATE.mode;
  const g = PAYLOAD.grids[gridKey];
  const bounds = getViewBounds();
  STATE.viewBounds = bounds;

  const isAI = STATE.layer === "ai_pred" || STATE.layer === "ai_err";
  const banner = document.getElementById("aiBanner");
  const aiMeta = g.layers.ai_pred;
  const inQ4 = STATE.day >= aiMeta.start_day && STATE.day < aiMeta.start_day + aiMeta.n_days;

  if (isAI) {
    banner.classList.add("show");
    if (inQ4) {
      const m = PAYLOAD.ai.spatial_models[gridKey === "korea" ? "korea_t1" : "global_t1"];
      banner.innerHTML = `<strong>PyTorch Residual U-Net v2 (t+1일 Q4 검증)</strong> · RMSE <strong>${m.ai.composite_risk.rmse}</strong> ` +
        `(지속성 ${m.persistence.composite_risk.rmse} 대비 <strong>+${m.improvement.composite_risk.rmse_reduction_pct}% 개선</strong>, R=${m.ai.composite_risk.r})`;
    } else {
      banner.innerHTML = `AI 예측 지도는 <strong>2024년 4분기(10-01 ~ 12-31)</strong> 테스트 기간에 생성되었습니다. 타임라인 우측 <strong>[Q4 검증]</strong> 버튼을 눌러 이동하세요.`;
    }
  } else {
    banner.classList.remove("show");
  }

  const nLat = g.n_lat, nLon = g.n_lon;
  const lInfo = LAYER_META[STATE.layer];
  const th = currentVessel().alert_threshold;

  const cacheKey = `${gridKey}|${STATE.layer}|${STATE.day}|${STATE.vessel}`;
  let validCount = offCache.validCount, sumVal = offCache.sumVal, highCount = offCache.highCount;
  if (offCache.key !== cacheKey) {
    const res = renderOceanFieldToCanvas(offCanvas, offCtx, gridKey, STATE.layer, STATE.day, th);
    validCount = res.validCount; sumVal = res.sumVal; highCount = res.highCount;
    offCache = { key: cacheKey, validCount, sumVal, highCount };
  }

  ctx.fillStyle = "#e8edf3";
  ctx.fillRect(0, 0, W, H);
  ctx.imageSmoothingEnabled = STATE.smooth;
  ctx.imageSmoothingQuality = "high";

  const fullLatMin = g.lat[0], fullLatMax = g.lat[nLat - 1];
  const sy = ((fullLatMax - bounds.latMax) / (fullLatMax - fullLatMin)) * nLat;
  const sh = ((bounds.latMax - bounds.latMin) / (fullLatMax - fullLatMin)) * nLat;
  const viewLonSpan = bounds.lonMax - bounds.lonMin;
  const viewLatSpan = bounds.latMax - bounds.latMin;

  if (gridKey === "global") {
    // 1) 전 지구 1.0°(180×360) 바다 위험장 (무한 수평 타일)
    for (const tileOffset of [-720, -360, 0, 360, 720]) {
      const tileStart = tileOffset, tileEnd = tileOffset + 360;
      const overlapStart = Math.max(bounds.lonMin, tileStart);
      const overlapEnd = Math.min(bounds.lonMax, tileEnd);
      if (overlapEnd <= overlapStart) continue;
      const sx = ((overlapStart - tileStart) / 360) * nLon;
      const sw = ((overlapEnd - overlapStart) / 360) * nLon;
      const dx = ((overlapStart - bounds.lonMin) / viewLonSpan) * W;
      const dw = ((overlapEnd - overlapStart) / viewLonSpan) * W;
      ctx.drawImage(offCanvas, sx, sy, sw, sh, dx, 0, dw, H);
    }

    // 2) 동북아·한반도 확대 시 0.25°(120×140) 고정밀 데이터 자동 중첩
    const kg = PAYLOAD.grids.korea;
    const kLon0 = kg.lon[0], kLon1 = kg.lon[kg.n_lon - 1];
    const kLat0 = kg.lat[0], kLat1 = kg.lat[kg.n_lat - 1];
    if (viewLonSpan < 160 && bounds.latMax > kLat0 && bounds.latMin < kLat1) {
      const kKey = `korea|${STATE.layer}|${STATE.day}|${STATE.vessel}`;
      if (koreaInlayCacheKey !== kKey) {
        renderOceanFieldToCanvas(koreaInlayCanvas, koreaInlayCtx, "korea", STATE.layer, STATE.day, th);
        koreaInlayCacheKey = kKey;
      }
      for (const tileOffset of [-360, 0, 360]) {
        const tLon0 = kLon0 + tileOffset, tLon1 = kLon1 + tileOffset;
        const oLon0 = Math.max(bounds.lonMin, tLon0), oLon1 = Math.min(bounds.lonMax, tLon1);
        const oLat0 = Math.max(bounds.latMin, kLat0), oLat1 = Math.min(bounds.latMax, kLat1);
        if (oLon1 <= oLon0 || oLat1 <= oLat0) continue;
        const ksX = ((oLon0 - tLon0) / (kLon1 - kLon0)) * kg.n_lon;
        const ksW = ((oLon1 - oLon0) / (kLon1 - kLon0)) * kg.n_lon;
        const ksY = ((kLat1 - oLat1) / (kLat1 - kLat0)) * kg.n_lat;
        const ksH = ((oLat1 - oLat0) / (kLat1 - kLat0)) * kg.n_lat;
        const kdX = ((oLon0 - bounds.lonMin) / viewLonSpan) * W;
        const kdW = ((oLon1 - oLon0) / viewLonSpan) * W;
        const kdY = ((bounds.latMax - oLat1) / viewLatSpan) * H;
        const kdH = ((oLat1 - oLat0) / viewLatSpan) * H;
        ctx.drawImage(koreaInlayCanvas, ksX, ksY, ksW, ksH, kdX, kdY, kdW, kdH);
      }
    }

    // 3) 전 지구 0.25°(720×1440) 고정밀 육지·해안선 오버레이 (확대 시에도 한반도급 선명도)
    if (landMaskCanvas.width > 0) {
      const lmW = landMaskCanvas.width, lmH = landMaskCanvas.height;
      const mSy = ((90.0 - bounds.latMax) / 180.0) * lmH;
      const mSh = ((bounds.latMax - bounds.latMin) / 180.0) * lmH;
      ctx.imageSmoothingEnabled = viewLonSpan < 90;
      for (const tileOffset of [-720, -360, 0, 360, 720]) {
        const tileStart = tileOffset, tileEnd = tileOffset + 360;
        const overlapStart = Math.max(bounds.lonMin, tileStart);
        const overlapEnd = Math.min(bounds.lonMax, tileEnd);
        if (overlapEnd <= overlapStart) continue;
        const mSx = ((overlapStart - tileStart) / 360.0) * lmW;
        const mSw = ((overlapEnd - overlapStart) / 360.0) * lmW;
        const dx = ((overlapStart - bounds.lonMin) / viewLonSpan) * W;
        const dw = ((overlapEnd - overlapStart) / viewLonSpan) * W;
        ctx.drawImage(landMaskCanvas, mSx, mSy, mSw, mSh, dx, 0, dw, H);
      }
      ctx.imageSmoothingEnabled = STATE.smooth;
    }
  } else {
    const fullLonMin = g.lon[0], fullLonMax = g.lon[nLon - 1];
    const sx = ((bounds.lonMin - fullLonMin) / (fullLonMax - fullLonMin)) * nLon;
    const sw = ((bounds.lonMax - bounds.lonMin) / (fullLonMax - fullLonMin)) * nLon;
    ctx.drawImage(offCanvas, sx, sy, sw, sh, 0, 0, W, H);
    if (landMaskCanvas.width > 0) {
      const lmW = landMaskCanvas.width, lmH = landMaskCanvas.height;
      const mSx = (bounds.lonMin / 360.0) * lmW;
      const mSw = (viewLonSpan / 360.0) * lmW;
      const mSy = ((90.0 - bounds.latMax) / 180.0) * lmH;
      const mSh = (viewLatSpan / 180.0) * lmH;
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(landMaskCanvas, mSx, mSy, mSw, mSh, 0, 0, W, H);
      ctx.imageSmoothingEnabled = STATE.smooth;
    }
  }

  // 미세 위경도선 (확대 배율에 따른 자동 간격)
  ctx.strokeStyle = "rgba(15, 23, 42, 0.08)";
  ctx.lineWidth = 1;
  ctx.fillStyle = "rgba(51, 65, 85, 0.72)";
  ctx.font = "11px Pretendard, Malgun Gothic, sans-serif";
  const latSpan = bounds.latMax - bounds.latMin;
  const lonSpan = bounds.lonMax - bounds.lonMin;
  const latStep = latSpan > 90 ? 30 : (latSpan > 40 ? 15 : (latSpan > 15 ? 5 : 2));
  const lonStep = lonSpan > 160 ? 60 : (lonSpan > 70 ? 30 : (lonSpan > 25 ? 10 : (lonSpan > 10 ? 5 : 2)));
  for (let lat = Math.ceil(bounds.latMin / latStep) * latStep; lat <= bounds.latMax; lat += latStep) {
    const y = latToViewY(lat, bounds, H);
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke();
    ctx.fillText(lat === 0 ? "0°" : (lat > 0 ? `${lat}°N` : `${-lat}°S`), 8, y - 4);
  }
  for (let lon = Math.ceil(bounds.lonMin / lonStep) * lonStep; lon <= bounds.lonMax; lon += lonStep) {
    const x = ((lon - bounds.lonMin) / lonSpan) * W;
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke();
    ctx.fillText(formatLonLabel(lon), x + 5, H - 7);
  }

  // A* 최단 항로 vs 안전 우회 항로 (화이트 헤일로로 시인성 극대화)
  if (STATE.showRoute && STATE.lastRoutes) {
    const drawRoute = (routeObj, color, lw, dash, halo) => {
      if (!routeObj || !routeObj.path || routeObj.path.length < 2) return;
      const stroke = (c, w, d) => {
        ctx.save();
        ctx.strokeStyle = c; ctx.lineWidth = w;
        ctx.lineCap = "round"; ctx.lineJoin = "round"; ctx.setLineDash(d);
        ctx.beginPath();
        let moved = false, prevX = 0;
        for (const pt of routeObj.path) {
          const x = lonToViewX(pt.lon, bounds, W), y = latToViewY(pt.lat, bounds, H);
          if (!moved || Math.abs(x - prevX) > W * 0.45) { ctx.moveTo(x, y); moved = true; }
          else ctx.lineTo(x, y);
          prevX = x;
        }
        ctx.stroke(); ctx.restore();
      };
      if (halo) stroke("rgba(255,255,255,0.88)", lw + 2.8, []);
      stroke(color, lw, dash);
    };
    drawRoute(STATE.lastRoutes.shortest, "#475569", 2.4, [7, 5], true);
    drawRoute(STATE.lastRoutes.safe, "#0d9488", 3.6, [], true);
  }

  // 한반도 인접 항만 라벨 겹침 방지 오프셋 (px)
  const PIN_OFFSETS = {
    incheon:    [-76, -12],
    pyeongtaek: [-60,  14],
    mokpo:      [-56,   4],
    jeju:       [ 10,  16],
    busan:      [ 10,  14],
    ulsan:      [ 12,   1],
    pohang:     [ 10, -14],
    shanghai:   [-62,   6],
  };

  // 18개 항만 핀 (깔끔한 화이트 라벨 캡슐)
  for (const p of PAYLOAD.ports) {
    if (p.lat < bounds.latMin - 2 || p.lat > bounds.latMax + 2) continue;
    const x = lonToViewX(p.lon, bounds, W), y = latToViewY(p.lat, bounds, H);
    if (x < -10 || x > W + 10 || y < -10 || y > H + 10) continue;

    const comp = portVesselRiskAt(p, STATE.day);
    const info = riskLevelInfo(comp);
    const isSel = p.id === STATE.selectedPortId;

    if (isSel || comp >= th) {
      ctx.beginPath();
      ctx.arc(x, y, isSel ? 12 : 9, 0, Math.PI * 2);
      ctx.strokeStyle = isSel ? "#0f4c81" : info.color;
      ctx.lineWidth = isSel ? 2.2 : 1.5;
      ctx.stroke();
    }
    ctx.beginPath();
    ctx.arc(x, y, isSel ? 6 : 4.8, 0, Math.PI * 2);
    ctx.fillStyle = info.color;
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = "#ffffff";
    ctx.stroke();

    const zoomNow = getFullExtent(STATE.mode).lonSpan / Math.max(1e-6, bounds.lonMax - bounds.lonMin);
    if (STATE.mode === "korea" || STATE.preset !== "world" || zoomNow > 1.4 || isSel || comp >= th || p.region === "global") {
      ctx.font = isSel ? "700 11.5px Pretendard, Malgun Gothic, sans-serif" : "600 10.8px Pretendard, Malgun Gothic, sans-serif";
      const lbl = `${p.name_ko.split("·")[0]} ${Math.round(comp)}`;
      const tw = ctx.measureText(lbl).width;
      const off = (STATE.mode === "korea" && PIN_OFFSETS[p.id]) ? PIN_OFFSETS[p.id] : [10, -6];
      const lx = Math.max(8, Math.min(W - tw - 14, x + off[0]));
      const ly = Math.max(18, Math.min(H - 10, y + off[1]));
      ctx.fillStyle = isSel ? "#0f4c81" : "rgba(255, 255, 255, 0.93)";
      ctx.strokeStyle = isSel ? "#0f4c81" : "rgba(148, 163, 184, 0.55)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(lx - 5, ly - 12, tw + 10, 17, 5);
      ctx.fill(); ctx.stroke();
      ctx.fillStyle = isSel ? "#ffffff" : "#0f172a";
      ctx.fillText(lbl, lx, ly);
    }
  }

  // 클릭한 임의 바다 위치 마커
  if (STATE.selectedSpot) {
    const sp = STATE.selectedSpot;
    if (sp.lat >= bounds.latMin - 2 && sp.lat <= bounds.latMax + 2) {
      const sx = lonToViewX(sp.lon, bounds, W), sy = latToViewY(sp.lat, bounds, H);
      if (sx >= -12 && sx <= W + 12 && sy >= -12 && sy <= H + 12) {
        ctx.save();
        ctx.strokeStyle = "#0f4c81"; ctx.lineWidth = 2.2;
        ctx.beginPath(); ctx.arc(sx, sy, 10, 0, Math.PI * 2); ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(sx - 14, sy); ctx.lineTo(sx - 5, sy);
        ctx.moveTo(sx + 5, sy); ctx.lineTo(sx + 14, sy);
        ctx.moveTo(sx, sy - 14); ctx.lineTo(sx, sy - 5);
        ctx.moveTo(sx, sy + 5); ctx.lineTo(sx, sy + 14);
        ctx.stroke();
        ctx.fillStyle = "#0f4c81";
        ctx.beginPath(); ctx.arc(sx, sy, 3.2, 0, Math.PI * 2); ctx.fill();
        ctx.restore();
      }
    }
  }

  const v = currentVessel();
  const modeLabel = STATE.mode === "korea" ? "한반도·동북아 0.25°" : `전 지구 (${GLOBAL_PRESETS[STATE.preset].name})`;
  document.getElementById("mapTitle").textContent = `${modeLabel} · ${lInfo.label}`;
  document.getElementById("vesselDescText").textContent =
    `${v.name_ko} 기준 (${v.desc} · 가중치 해무 ${Math.round(v.w_fog*100)}% / 풍랑 ${Math.round(v.w_sea*100)}% / 열·빙 ${Math.round(v.w_therm*100)}%)`;

  const meanStr = validCount > 0 ? (sumVal / validCount).toFixed(1) : "—";
  const hiStr = (validCount > 0 && ["composite","fog","wind_wave","thermal_ice","ai_pred"].includes(STATE.layer))
    ? ` · 경계(≥${th}) ${(highCount / validCount * 100).toFixed(1)}%` : "";
  document.getElementById("mapStatsText").textContent = `해역 평균 ${meanStr}${hiStr}`;

  document.getElementById("thresholdLegend").innerHTML =
    `경보 기준 · <span style="color:#0d9488;font-weight:600">정상 &lt;${th-18}</span> · <span style="color:#d97706;font-weight:600">주의 ${th-18}–${th-1}</span> · <span style="color:#ea580c;font-weight:600">경계 ${th}–${th+19}</span> · <span style="color:#dc2626;font-weight:600">심각 ≥${th+20}</span>`;

  const zoomRatio = getFullExtent(STATE.mode).lonSpan / Math.max(1e-6, bounds.lonMax - bounds.lonMin);
  document.getElementById("zoomReadout").textContent = `${zoomRatio.toFixed(1)}×`;

  renderSelectedCalc();
  drawColorbar(lInfo);
}

function renderSelectedCalc() {
  const v = currentVessel();
  const th = v.alert_threshold;
  const dStr = PAYLOAD.dates[STATE.day];
  let title = "", fog = null, seaRaw = null, therm = null, sst = null, dt = null, waveM = null, isPort = false;

  if (STATE.selectedSpot) {
    const sp = STATE.selectedSpot;
    const dLat = sp.lat >= 0 ? `${sp.lat.toFixed(1)}°N` : `${(-sp.lat).toFixed(1)}°S`;
    const dLon = formatLonLabel(sp.lon);
    title = `선택 해역 (${dLat}, ${dLon}) · ${dStr}`;
    fog = decodeVal(sp.gridKey, "fog", STATE.day, sp.iy, sp.ix);
    seaRaw = decodeVal(sp.gridKey, "wind_wave", STATE.day, sp.iy, sp.ix);
    therm = decodeVal(sp.gridKey, "thermal_ice", STATE.day, sp.iy, sp.ix);
    sst = decodeVal(sp.gridKey, "sst", STATE.day, sp.iy, sp.ix);
    dt = decodeVal(sp.gridKey, "dt", STATE.day, sp.iy, sp.ix);
  } else {
    const p = PORT_MAP[STATE.selectedPortId];
    if (p) {
      isPort = true;
      const s = p.series;
      title = `${p.name_ko} · ${dStr}`;
      fog = s.fog_risk[STATE.day];
      seaRaw = s.sea_risk[STATE.day];
      therm = s.thermal_ice_risk[STATE.day];
      sst = s.sst[STATE.day];
      dt = s.dt_air_sst[STATE.day];
      waveM = s.wave_m[STATE.day];
    }
  }

  document.getElementById("calcLocationTitle").textContent = title;
  if (fog === null || seaRaw === null || therm === null) {
    document.getElementById("calcRiskBadge").className = "badge lvl-safe";
    document.getElementById("calcRiskBadge").textContent = "육지/결측";
    document.getElementById("calcBars").innerHTML = `<div class="muted">바다 위를 클릭하면 계산값이 표시됩니다.</div>`;
    document.getElementById("calcSumBox").innerHTML = "";
    return;
  }

  const seaAdj = Math.min(100, seaRaw * v.wave_scale);
  const mx = Math.max(fog, seaAdj, therm);
  const wa = v.w_fog * fog + v.w_sea * seaAdj + v.w_therm * therm;
  const partMax = 0.55 * mx;
  const partAvg = 0.45 * wa;
  const total = Math.min(100, partMax + partAvg);
  const lvl = riskLevelInfo(total);

  const badge = document.getElementById("calcRiskBadge");
  badge.className = `badge ${lvl.cls}`;
  badge.textContent = `${lvl.label} ${total.toFixed(1)}점`;

  const wf = Math.round(v.w_fog * 100), ws = Math.round(v.w_sea * 100), wt = Math.round(v.w_therm * 100);
  const fogSub = (sst != null && dt != null) ? `수온 ${sst.toFixed(1)}°C · 해기차 ${dt >= 0 ? "+" : ""}${dt.toFixed(1)}°C` : "";
  const seaSub = isPort
    ? (waveM != null ? `파고 ${waveM.toFixed(1)}m${v.wave_scale !== 1 ? ` (×${v.wave_scale})` : ""}` : "결빙기 · 바람/기압 기준")
    : (v.wave_scale !== 1 ? `선종 보정 ×${v.wave_scale}` : "바람·기압 기준");
  const thSub = sst != null ? (sst >= 25.5 ? "고수온 구간" : (sst < 2 ? "저수온·결빙 구간" : "평온")) : "";

  const barRow = (name, val, col, sub, wPct) => `
    <div class="calc-item">
      <div class="calc-item-top">
        <span>${name} <span class="calc-item-sub">(${sub} · 비중 ${wPct}%)</span></span>
        <span style="color:${col};">${val.toFixed(1)}점</span>
      </div>
      <div class="calc-track"><div class="calc-fill" style="width:${Math.min(100, Math.max(0, val))}%;background:${col};"></div></div>
    </div>`;

  document.getElementById("calcBars").innerHTML =
    barRow("안개(해무)", fog, "#3b82f6", fogSub, wf) +
    barRow("풍랑·바람", seaAdj, "#f59e0b", seaSub, ws) +
    barRow("얼음·수온", therm, "#e11d48", thSub, wt);

  document.getElementById("calcSumBox").innerHTML = `
    <div class="calc-sum-row"><span>① 가장 큰 위험 × 55%</span><strong>${mx.toFixed(1)} × 0.55 = ${partMax.toFixed(1)}</strong></div>
    <div class="calc-sum-row"><span>② 3요소 가중평균 × 45%</span><strong>${wa.toFixed(1)} × 0.45 = ${partAvg.toFixed(1)}</strong></div>
    <div class="calc-total"><span>최종 점수 (${v.name_ko})</span><span style="color:${lvl.color};">${total.toFixed(1)}점 <span style="font-size:0.75rem;font-weight:600;color:var(--muted);">(경계 ${th}↑)</span></span></div>
  `;
}

function drawColorbar(lInfo) {
  const c = document.getElementById("colorbarCanvas");
  const ctx = c.getContext("2d");
  const lut = LUTS[lInfo.lut];
  for (let x = 0; x < c.width; x++) {
    const ci = Math.round((x / (c.width - 1)) * 255) * 3;
    ctx.fillStyle = `rgb(${lut[ci]},${lut[ci+1]},${lut[ci+2]})`;
    ctx.fillRect(x, 0, 1, c.height);
  }
  document.getElementById("legendMin").textContent = lInfo.min;
  document.getElementById("legendMax").textContent = lInfo.max;
  document.getElementById("legendUnit").textContent = lInfo.unit;
}

// ============================================================
// 5. A* Route Panel (Clean Light Profile Chart)
// ============================================================
function renderRoutePanel() {
  const banner = document.getElementById("routeTradeoffBanner");
  const metrics = document.getElementById("routeMetrics");
  const canvas = document.getElementById("routeCanvas");
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  const rr = STATE.lastRoutes;
  if (!rr || !rr.shortest || !rr.safe) {
    banner.className = "tradeoff-strip warn";
    banner.textContent = "출발항과 도착항을 서로 다르게 선택하면 A* 알고리즘이 최단 해상 항로와 안전 우회 항로를 비교합니다.";
    metrics.innerHTML = "";
    return;
  }

  const { shortest: sh, safe: sf, pA, pB, gKey } = rr;
  const distDiffKm = sf.totalKm - sh.totalKm;
  const distPct = (distDiffKm / Math.max(1, sh.totalKm)) * 100;
  const maxRedPct = sh.maxRisk > 0 ? ((sh.maxRisk - sf.maxRisk) / sh.maxRisk) * 100 : 0;
  const avgRedPct = sh.avgRisk > 0 ? ((sh.avgRisk - sf.avgRisk) / sh.avgRisk) * 100 : 0;
  const th = currentVessel().alert_threshold;

  if (maxRedPct >= 2.0 || avgRedPct >= 3.0) {
    banner.className = "tradeoff-strip";
    banner.innerHTML =
      `<strong>우회 효과 (${gKey === "korea" ? "한반도 0.25°" : "전구 해상"} A* 탐색)</strong> · ` +
      `거리 <strong>+${distPct.toFixed(1)}% (+${Math.round(distDiffKm).toLocaleString()} km)</strong> 증가로 ` +
      `최대 위험도 <strong>${sh.maxRisk.toFixed(1)} → ${sf.maxRisk.toFixed(1)} (${maxRedPct >= 0 ? "-" : "+"}${Math.abs(maxRedPct).toFixed(1)}%)</strong>, ` +
      `평균 위험도 <strong>${sh.avgRisk.toFixed(1)} → ${sf.avgRisk.toFixed(1)} (${avgRedPct >= 0 ? "-" : "+"}${Math.abs(avgRedPct).toFixed(1)}%)</strong> 감소`;
  } else if (sh.maxRisk < th) {
    banner.className = "tradeoff-strip";
    banner.innerHTML = `<strong>우회 불필요</strong> · 최단 해상 항로(${Math.round(sh.totalKm).toLocaleString()} km) 전 구간이 ${currentVessel().name_ko} 안전 기준(&lt;${th}점) 이내입니다.`;
  } else {
    banner.className = "tradeoff-strip warn";
    banner.innerHTML = `<strong>광역 고위험 해역</strong> · 출발·도착지 주변 또는 광범위 해역이 경계(≥${th}점) 이상입니다. 회피 강도를 높이거나 출항 시간 조정을 검토하세요.`;
  }

  metrics.innerHTML = `
    <div class="stat-cell"><div class="k">최단 해상 항로</div><div class="v">${Math.round(sh.totalKm).toLocaleString()} km</div><div class="s">최대 ${sh.maxRisk.toFixed(1)} · 평균 ${sh.avgRisk.toFixed(1)}</div></div>
    <div class="stat-cell"><div class="k">A* 안전 우회</div><div class="v" style="color:var(--teal)">${Math.round(sf.totalKm).toLocaleString()} km</div><div class="s">거리 ${distPct >= 0 ? "+" : ""}${distPct.toFixed(1)}%</div></div>
    <div class="stat-cell"><div class="k">최대 위험 변화</div><div class="v" style="color:${riskLevelInfo(sf.maxRisk).color}">${sh.maxRisk.toFixed(1)} → ${sf.maxRisk.toFixed(1)}</div><div class="s">${maxRedPct >= 0 ? "-" : "+"}${Math.abs(maxRedPct).toFixed(1)}%</div></div>
    <div class="stat-cell"><div class="k">평균 위험 변화</div><div class="v">${sh.avgRisk.toFixed(1)} → ${sf.avgRisk.toFixed(1)}</div><div class="s">${avgRedPct >= 0 ? "-" : "+"}${Math.abs(avgRedPct).toFixed(1)}%</div></div>
    <div class="stat-cell"><div class="k">경계(≥${th}) 구간</div><div class="v">${sh.highPct.toFixed(0)}% → ${sf.highPct.toFixed(0)}%</div><div class="s">${currentVessel().name_ko}</div></div>
  `;

  const W = canvas.width, H = canvas.height;
  const padL = 38, padR = 16, padT = 18, padB = 22;
  const cw = W - padL - padR, ch = H - padT - padB;
  const yOf = v => padT + ch * (1 - Math.max(0, Math.min(100, v)) / 100);

  [0, 50, 100].forEach(g => {
    const y = yOf(g);
    ctx.strokeStyle = "#f1f5f9"; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
  });

  const yTh = yOf(th);
  ctx.strokeStyle = "rgba(234, 88, 12, 0.5)"; ctx.setLineDash([4, 4]);
  ctx.beginPath(); ctx.moveTo(padL, yTh); ctx.lineTo(W - padR, yTh); ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = "#64748b"; ctx.font = "11px Pretendard, Malgun Gothic, sans-serif";
  ctx.fillText(String(th), 12, yTh + 4);
  ctx.fillText(`출발: ${pA.name_ko.split("·")[0]}`, padL, H - 5);
  ctx.fillText(`도착: ${pB.name_ko.split("·")[0]}`, W - padR - 86, H - 5);

  const plotPath = (path, color, lw, dash) => {
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = lw; ctx.setLineDash(dash);
    ctx.beginPath();
    path.forEach((pt, i) => {
      const x = padL + (i / Math.max(1, path.length - 1)) * cw, y = yOf(pt.risk);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke(); ctx.restore();
  };
  plotPath(sh.path, "#94a3b8", 1.8, [6, 4]);
  plotPath(sf.path, "#0d9488", 2.4, []);
  ctx.fillStyle = "#334155";
  ctx.fillText("┄ 최단 항로 위험   ━ A* 안전 우회 위험", padL + 4, 12);
}

// ============================================================
// 6. Right Inspector: Ports & Light-Mode Uncertainty Chart
// ============================================================
function renderPortList() {
  const listEl = document.getElementById("portList");
  const filtered = PAYLOAD.ports.filter(p => STATE.portFilter === "all" || p.region === STATE.portFilter);
  listEl.innerHTML = filtered.map(p => {
    const v = portVesselRiskAt(p, STATE.day);
    const info = riskLevelInfo(v);
    const active = p.id === STATE.selectedPortId ? "active" : "";
    return `<button class="port-item ${active}" data-pid="${p.id}">
      <span class="port-name-wrap"><span class="dot" style="background:${info.color}"></span>${p.name_ko.split("·")[0]}</span>
      <span class="badge ${info.cls}">${v.toFixed(0)}</span>
    </button>`;
  }).join("");

  listEl.querySelectorAll(".port-item").forEach(btn => {
    btn.addEventListener("click", () => {
      STATE.selectedSpot = null;
      STATE.selectedPortId = btn.dataset.pid;
      renderPortList(); renderPortDetail(); renderMap();
    });
  });
}

function renderPortDetail() {
  const p = PORT_MAP[STATE.selectedPortId];
  if (!p) return;
  const d = STATE.day, s = p.series, v = currentVessel();
  const comp = portVesselRiskAt(p, d);
  const info = riskLevelInfo(comp);
  const seaAdj = Math.min(100, (s.sea_risk[d] ?? 0) * v.wave_scale);

  document.getElementById("portName").textContent = `${p.name_ko} (${p.name_en})`;
  document.getElementById("portDesc").textContent = `${p.desc} · 주 위험요인: ${p.dominant_hazard}`;
  const badge = document.getElementById("portRiskBadge");
  badge.textContent = `${info.label} ${comp.toFixed(1)}`;
  badge.className = `badge ${info.cls}`;

  const fmt = (val, u = "") => val == null ? "—" : `${val}${u}`;
  document.getElementById("portKpis").innerHTML = `
    <div class="stat-cell"><div class="k">실제 최대파고</div><div class="v" style="color:var(--brand)">${fmt(s.wave_m[d], " m")}</div><div class="s">너울 ${fmt(s.swell_m[d], "m")}</div></div>
    <div class="stat-cell"><div class="k">해무 위험</div><div class="v">${fmt(s.fog_risk[d])}</div><div class="s">습도 ${fmt(s.rhum[d], "%")}</div></div>
    <div class="stat-cell"><div class="k">풍랑 (선종반영)</div><div class="v" style="color:var(--orange)">${seaAdj.toFixed(1)}</div><div class="s">풍속 ${fmt(s.wspd[d], " m/s")}</div></div>
    <div class="stat-cell"><div class="k">SST / 해기차</div><div class="v">${fmt(s.sst[d], "°")} / ${s.dt_air_sst[d] >= 0 ? "+" : ""}${fmt(s.dt_air_sst[d], "°")}</div><div class="s">기온 ${fmt(s.t_air[d], "°C")}</div></div>
    <div class="stat-cell"><div class="k">해면기압</div><div class="v">${fmt(s.slp[d])}</div><div class="s">hPa</div></div>
    <div class="stat-cell"><div class="k">해빙 / 열·결빙</div><div class="v">${fmt(s.icec[d], "%")}</div><div class="s">위험 ${fmt(s.thermal_ice_risk[d])}</div></div>
  `;

  const aiP = PAYLOAD.ai.port_predictions_t1[p.id];
  const q4Idx = aiP ? aiP.test_days.indexOf(d) : -1;
  const mW = aiP?.metrics?.wave_m_ai, mC = aiP?.metrics?.composite_ai;
  if (q4Idx >= 0) {
    const w50 = aiP.pred_wave_m[q4Idx], w10 = aiP.pred_wave_p10[q4Idx], w90 = aiP.pred_wave_p90[q4Idx];
    const c50 = aiP.pred_composite_risk[q4Idx], c10 = aiP.pred_comp_p10[q4Idx], c90 = aiP.pred_comp_p90[q4Idx];
    const wTxt = w50 != null ? `예측 파고 <strong>${w50}m</strong> (80% 범위 ${w10}~${w90}m · 실제 ${fmt(s.wave_m[d], "m")})` : `해빙기 파고 결측`;
    document.getElementById("portAiBox").innerHTML =
      `<strong>Quantile Port-GRU 익일 예측 (${PAYLOAD.dates[d]})</strong><br/>${wTxt}<br/>` +
      `표준 종합위험 <strong>${c50}점</strong> (80% 범위 ${c10}~${c90}점 · 실제 ${fmt(s.composite_risk[d])}점)`;
  } else {
    document.getElementById("portAiBox").innerHTML =
      `<strong>Quantile Port-GRU (Q4 검증)</strong> · 파고 RMSE <strong>${mW ? mW.rmse + "m" : "—"}</strong> ` +
      `(80% 포함률 <strong>${mW ? mW.coverage_80_pct + "%" : "—"}</strong>) · 종합 RMSE <strong>${mC ? mC.rmse : "—"}</strong>` +
      `<br/><span class="muted">10~12월 날짜 선택 시 당일 예측 범위가 표시됩니다.</span>`;
  }
  drawPortChart(p, aiP);
}

function drawPortChart(p, aiP) {
  const c = document.getElementById("portChartCanvas");
  const ctx = c.getContext("2d");
  const W = c.width, H = c.height;
  ctx.clearRect(0, 0, W, H);

  const padL = 42, padR = 12, padT = 20, padB = 24;
  const cw = W - padL - padR, ch = H - padT - padB;
  const n = PAYLOAD.dates.length;
  const xOf = idx => padL + (idx / (n - 1)) * cw;

  // Q4 검증 구간 은은한 배경
  const xQ4 = xOf(Q4_START);
  ctx.fillStyle = "rgba(15, 76, 129, 0.06)";
  ctx.fillRect(xQ4, padT, W - padR - xQ4, ch);
  ctx.fillStyle = "#0f4c81";
  ctx.font = "600 10px Pretendard, Malgun Gothic, sans-serif";
  ctx.fillText("Q4 AI검증", xQ4 + 5, padT + 12);

  if (STATE.portChartMode === "wave") {
    const waves = p.series.wave_m;
    const p90Arr = aiP ? aiP.pred_wave_p90.filter(v => v != null) : [];
    const maxW = Math.max(2.0, ...waves.filter(v => v != null), ...p90Arr) * 1.1;
    const yOf = v => padT + ch * (1 - Math.max(0, v) / maxW);

    for (let k = 0; k <= 4; k++) {
      const gv = (maxW * k) / 4, y = yOf(gv);
      ctx.strokeStyle = "#f1f5f9"; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
      ctx.fillStyle = "#64748b"; ctx.fillText(gv.toFixed(1) + "m", 4, y + 3);
    }

    if (aiP) {
      ctx.fillStyle = "rgba(220, 38, 38, 0.14)";
      ctx.beginPath();
      const validPts = [];
      aiP.test_days.forEach((dIdx, i) => {
        if (aiP.pred_wave_p10[i] != null && aiP.pred_wave_p90[i] != null) {
          validPts.push([xOf(dIdx), yOf(aiP.pred_wave_p90[i]), yOf(aiP.pred_wave_p10[i])]);
        }
      });
      if (validPts.length > 1) {
        validPts.forEach(([x, yHi], i) => { if (i === 0) ctx.moveTo(x, yHi); else ctx.lineTo(x, yHi); });
        for (let i = validPts.length - 1; i >= 0; i--) ctx.lineTo(validPts[i][0], validPts[i][2]);
        ctx.closePath(); ctx.fill();
      }
    }

    ctx.beginPath();
    let st = false;
    waves.forEach((v, i) => {
      if (v == null) { st = false; return; }
      const x = xOf(i), y = yOf(v);
      if (!st) { ctx.moveTo(x, y); st = true; } else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = "#0f4c81"; ctx.lineWidth = 1.6; ctx.stroke();

    if (aiP) {
      ctx.save(); ctx.strokeStyle = "#dc2626"; ctx.lineWidth = 1.5; ctx.setLineDash([4, 3]);
      ctx.beginPath();
      let s2 = false;
      aiP.test_days.forEach((dIdx, i) => {
        const v = aiP.pred_wave_m[i];
        if (v == null) { s2 = false; return; }
        const x = xOf(dIdx), y = yOf(v);
        if (!s2) { ctx.moveTo(x, y); s2 = true; } else ctx.lineTo(x, y);
      });
      ctx.stroke(); ctx.restore();
    }
    ctx.fillStyle = "#334155";
    ctx.fillText("━ 실제 파고(m)   ┄ AI예측(P50)   ■ 80% 신뢰구간", padL + 4, 13);
  } else {
    const yOf = v => padT + ch * (1 - Math.max(0, Math.min(100, v)) / 100);
    const th = currentVessel().alert_threshold;
    [0, 25, 50, 75, 100].forEach(g => {
      const y = yOf(g);
      ctx.strokeStyle = "#f1f5f9";
      ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
      ctx.fillStyle = "#64748b"; ctx.fillText(String(g), 12, y + 3);
    });
    ctx.save(); ctx.strokeStyle = "rgba(234,88,12,0.55)"; ctx.setLineDash([4, 3]);
    ctx.beginPath(); ctx.moveTo(padL, yOf(th)); ctx.lineTo(W - padR, yOf(th)); ctx.stroke(); ctx.restore();

    if (aiP && STATE.vessel === "standard") {
      ctx.fillStyle = "rgba(15, 76, 129, 0.12)";
      ctx.beginPath();
      aiP.test_days.forEach((dIdx, i) => {
        const x = xOf(dIdx), y = yOf(aiP.pred_comp_p90[i]);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      for (let i = aiP.test_days.length - 1; i >= 0; i--) ctx.lineTo(xOf(aiP.test_days[i]), yOf(aiP.pred_comp_p10[i]));
      ctx.closePath(); ctx.fill();
    }

    const plotLine = (arr, col, lw) => {
      ctx.beginPath();
      arr.forEach((v, i) => { const x = xOf(i), y = yOf(v ?? 0); if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y); });
      ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.stroke();
    };
    plotLine(p.series.fog_risk, "#60a5fa", 1.1);
    plotLine(p.series.sea_risk.map(v => Math.min(100, (v ?? 0) * currentVessel().wave_scale)), "#f59e0b", 1.1);
    plotLine(PAYLOAD.dates.map((_, i) => portVesselRiskAt(p, i)), "#0f172a", 1.7);
    ctx.fillStyle = "#334155";
    ctx.fillText(`━ 종합(${currentVessel().name_ko})  ━ 해무  ━ 풍랑  ┄ 경계(${th})`, padL + 4, 13);
  }

  const monthStarts = [0, 31, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335];
  ctx.fillStyle = "#64748b";
  monthStarts.forEach((dIdx, m) => ctx.fillText(`${m + 1}월`, xOf(dIdx), H - 6));

  const cx = xOf(STATE.day);
  ctx.strokeStyle = "#ea580c"; ctx.lineWidth = 1.6;
  ctx.beginPath(); ctx.moveTo(cx, padT); ctx.lineTo(cx, padT + ch); ctx.stroke();
}

// ============================================================
// 7. Bottom 4 Tabs
// ============================================================
function renderAiAndDiagnosis() {
  const ai = PAYLOAD.ai;
  document.getElementById("aiMetaDesc").innerHTML =
    `디바이스: <strong>${ai.device}</strong> (PyTorch ${ai.pytorch_version}) · ` +
    `학습 <strong>${ai.split.train_period}</strong> / 테스트 <strong>${ai.split.test_period}</strong> (미래 누수 차단)`;

  const rows = [
    ["한반도·동북아 0.25° U-Net v2", "t+1일", ai.spatial_models.korea_t1, "composite_risk"],
    ["한반도·동북아 0.25° U-Net v2", "t+3일", ai.spatial_models.korea_t3, "composite_risk"],
    ["전 지구 1.0° Circular U-Net v2", "t+1일", ai.spatial_models.global_t1, "composite_risk"],
    ["전 지구 1.0° Circular U-Net v2", "t+3일", ai.spatial_models.global_t3, "composite_risk"],
    ["18개 항만 Quantile GRU (실제파고 m)", "t+1일", ai.port_models.t1, "wave_m"],
    ["18개 항만 Quantile GRU (실제파고 m)", "t+3일", ai.port_models.t3, "wave_m"],
    ["18개 항만 Quantile GRU (종합위험)", "t+1일", ai.port_models.t1, "composite_risk"],
    ["18개 항만 Quantile GRU (종합위험)", "t+3일", ai.port_models.t3, "composite_risk"],
  ];

  document.getElementById("aiMetricsTable").innerHTML = `
    <thead>
      <tr>
        <th>모델 / 대상</th><th>선행</th><th>v2 RMSE</th><th>지속성 RMSE</th><th>개선율</th>
        <th>v1 RMSE</th><th>상관계수 R</th><th>F1 / 80% 포함률</th><th>학습시간</th>
      </tr>
    </thead>
    <tbody>
      ${rows.map(([name, lead, obj, key]) => {
        const a = obj.ai[key], ps = obj.persistence[key], imp = obj.improvement[key].rmse_reduction_pct;
        const unit = key === "wave_m" ? " m" : "";
        const v1Str = obj.v1_reference ? `${obj.v1_reference.rmse}` : "—";
        const extra = a.coverage_80_pct != null ? `포함 ${a.coverage_80_pct}%` : (a.alert_f1 != null ? `F1 ${a.alert_f1}` : "—");
        return `<tr>
          <td><strong>${name}</strong></td><td>${lead}</td>
          <td class="good-txt">${a.rmse}${unit}</td><td>${ps.rmse}${unit}</td>
          <td class="${imp >= 0 ? "good-txt" : ""}">${imp >= 0 ? "+" : ""}${imp}%</td>
          <td class="muted">${v1Str}</td><td>${a.r}</td><td>${extra}</td><td>${obj.train_sec}s</td>
        </tr>`;
      }).join("")}
    </tbody>`;

  const errTbl = document.getElementById("koreaErrorTable");
  errTbl.innerHTML = `
    <thead>
      <tr><th>순위</th><th>날짜 (Q4)</th><th>일별 RMSE</th><th>편향</th><th>평균 |ΔSLP|</th><th>최대 풍속</th><th>물리적 오차 원인 진단</th></tr>
    </thead>
    <tbody>
      ${(ai.korea_error_diagnosis || []).map((r, i) => `
        <tr class="clickable" data-day="${r.day_idx}">
          <td>#${i + 1}</td><td><strong>${r.date}</strong></td>
          <td class="warn-txt">${r.rmse}</td>
          <td>${r.bias >= 0 ? "+" : ""}${r.bias}</td>
          <td>${r.mean_abs_dslp_hpa} hPa</td><td>${r.max_wspd_ms} m/s</td>
          <td style="text-align:left">${r.cause}</td>
        </tr>
      `).join("")}
    </tbody>`;
  errTbl.querySelectorAll("tr.clickable").forEach(tr => {
    tr.addEventListener("click", () => {
      setMode("korea"); setLayer("ai_err"); setDay(Number(tr.dataset.day));
      scrollToMap();
    });
  });
}

function renderGroundTruthAndTop10() {
  const gts = PAYLOAD.verification.ground_truth_cases;
  const grid = document.getElementById("gtGrid");
  grid.innerHTML = gts.map(g => `
    <div class="gt-card" data-day="${g.day_idx}" data-pid="${g.port_id}">
      <div style="display:flex;justify-content:space-between;align-items:center;">
        <span class="badge lvl-high">${g.date}</span>
        <span class="badge lvl-safe">${g.match_verdict.split("(")[0].trim()}</span>
      </div>
      <h4>${g.title}</h4>
      <p><strong>모델 포착:</strong> 종합 ${g.model_signal.composite} · 해무 ${g.model_signal.fog} · 풍랑 ${g.model_signal.sea} · 파고 ${g.model_signal.wave_m}m</p>
      <p><strong>실제 2024 기록:</strong> ${g.actual_record}</p>
    </div>
  `).join("");
  grid.querySelectorAll(".gt-card").forEach(card => {
    card.addEventListener("click", () => {
      STATE.selectedSpot = null;
      STATE.selectedPortId = card.dataset.pid;
      setMode("korea"); setLayer("composite"); setDay(Number(card.dataset.day));
      scrollToMap();
    });
  });

  const buildTop = (id, events, tmode) => {
    const el = document.getElementById(id);
    el.innerHTML = `
      <thead><tr><th>#</th><th>날짜</th><th>경계 비율</th><th>평균 종합</th><th>해무</th><th>풍랑</th></tr></thead>
      <tbody>
        ${events.map((ev, i) => `
          <tr class="clickable" data-day="${ev.day_idx}" data-tmode="${tmode}">
            <td>${i + 1}</td><td><strong>${ev.date}</strong></td>
            <td class="warn-txt">${ev.high_risk_pct}%</td><td>${ev.mean_composite}</td>
            <td>${ev.mean_fog}</td><td>${ev.mean_wind_wave}</td>
          </tr>
        `).join("")}
      </tbody>`;
    el.querySelectorAll("tr.clickable").forEach(tr => {
      tr.addEventListener("click", () => {
        setMode(tr.dataset.tmode); setDay(Number(tr.dataset.day));
        scrollToMap();
      });
    });
  };
  buildTop("koreaTopTable", PAYLOAD.stats.korea.top10_events, "korea");
  buildTop("globalTopTable", PAYLOAD.stats.global.top10_events, "global");
}

function renderAuditAndSensitivity() {
  const vf = PAYLOAD.verification;
  const aTbl = document.getElementById("rawAuditTable");
  aTbl.innerHTML = `
    <thead>
      <tr><th>항만·해협</th><th>날짜</th><th>원본 SST</th><th>원본 기온</th><th>해기차</th><th>습도</th><th>풍속</th><th>실측파고</th><th>수동검산</th><th>대시보드</th><th>오차</th><th>판정</th></tr>
    </thead>
    <tbody>
      ${vf.raw_audits.map(a => {
        const r = a.raw_inputs;
        return `<tr class="clickable" data-day="${a.day_idx}" data-pid="${a.port_id}">
          <td><strong>${a.port_name}</strong></td><td>${a.date}</td>
          <td>${r.sst_c.toFixed(2)}°C</td><td>${r.t_air_c.toFixed(2)}°C</td>
          <td>${r.dt_air_sst_c >= 0 ? "+" : ""}${r.dt_air_sst_c.toFixed(2)}°</td>
          <td>${r.rhum_pct.toFixed(1)}%</td><td>${r.wspd_ms.toFixed(2)}m/s</td>
          <td>${r.wave_m != null ? r.wave_m + "m" : "해빙"}</td>
          <td class="good-txt">${a.formula_steps.composite_calc.toFixed(2)}</td>
          <td>${a.dashboard_values.composite_risk}</td>
          <td>${a.abs_diff.toFixed(4)}</td>
          <td><span class="badge lvl-safe">${a.status}</span></td>
        </tr>`;
      }).join("")}
    </tbody>`;
  aTbl.querySelectorAll("tr.clickable").forEach(tr => {
    tr.addEventListener("click", () => {
      STATE.selectedSpot = null;
      STATE.selectedPortId = tr.dataset.pid;
      setDay(Number(tr.dataset.day));
      scrollToMap();
    });
  });

  document.getElementById("vesselSensTable").innerHTML = `
    <thead><tr><th>항만·해협</th><th>소형어선(≥45)</th><th>여객선(≥50)</th><th>표준(≥55)</th><th>대형선(≥60)</th></tr></thead>
    <tbody>
      ${vf.vessel_sensitivity.map(r => `
        <tr><td><strong>${r.port_name}</strong></td><td class="warn-txt">${r.small_fishing}일</td><td>${r.coastal_ferry}일</td><td>${r.standard}일</td><td class="good-txt">${r.large_container}일</td></tr>
      `).join("")}
    </tbody>`;

  document.getElementById("threshSensTable").innerHTML = `
    <thead><tr><th>항만·해협</th><th>≥45점</th><th>≥50점</th><th>≥55점(기본)</th><th>≥60점</th><th>≥65점</th></tr></thead>
    <tbody>
      ${vf.threshold_sensitivity.map(r => `
        <tr><td><strong>${r.port_name}</strong></td><td>${r.th_45}일</td><td>${r.th_50}일</td><td><strong>${r.th_55}일</strong></td><td>${r.th_60}일</td><td>${r.th_65}일</td></tr>
      `).join("")}
    </tbody>`;

  document.getElementById("scopeGrid").innerHTML = vf.scope_and_limitations.map(item => `
    <div class="scope-item"><strong>${item.title}</strong><div style="color:var(--ink-2)">${item.detail}</div></div>
  `).join("");

  const agg = vf.aggregation_and_missingness;
  if (agg) {
    document.getElementById("aggPolicyBox").innerHTML =
      `• <strong>단위 구분</strong>: ${agg.unit_distinction_note}<br>• <strong>결측 교집합</strong>: ${agg.missing_intersection_policy.policy_summary}`;
    document.getElementById("aggAuditTable").innerHTML = `
      <thead><tr><th>해역 격자</th><th>3D 바다 분모(칸×일)</th><th>3D 고위험(≥55)</th><th>icec 바다 평균(0% 포함)</th><th>0% 제외 오류</th><th>판정</th></tr></thead>
      <tbody>
        ${agg.grid_denominator_audits.map(g => `
          <tr>
            <td><strong>${g.label}</strong></td>
            <td>${g.total_ocean_grid_days_3d.toLocaleString()}</td>
            <td><strong>${g.high_risk_grid_days_3d.toLocaleString()}</strong> (${g.high_risk_3d_pct}%)</td>
            <td class="good-txt">${g.icec_ocean_mean_pct}%</td>
            <td class="warn-txt">${g.icec_if_drop_zero_pct}%</td>
            <td><span class="badge lvl-safe">${g.status}</span></td>
          </tr>
        `).join("")}
      </tbody>`;
  }

  if (vf.spatial_shift_sensitivity) {
    document.getElementById("spatialShiftTable").innerHTML = `
      <thead><tr><th>항만</th><th>이동 방향</th><th>원래 1D 일수</th><th>이동 후 1D 일수</th><th>변화</th><th>평균 위험도</th></tr></thead>
      <tbody>
        ${vf.spatial_shift_sensitivity.map(r => `
          <tr>
            <td><strong>${r.port_name}</strong></td><td>${r.shift_desc}</td>
            <td>${r.orig_high_days}일</td><td><strong>${r.shifted_high_days}일</strong></td>
            <td>${r.delta_days >= 0 ? "+" : ""}${r.delta_days}일</td>
            <td>${r.orig_mean_risk} → ${r.shifted_mean_risk}</td>
          </tr>
        `).join("")}
      </tbody>`;
  }

  const cgp = vf.cpu_gpu_parity;
  if (cgp) {
    document.getElementById("cpuGpuMeta").textContent =
      `비교 환경: CPU vs ${cgp.gpu_name} (${cgp.dtype}, 기준일 ${cgp.test_date}) · 0~100점 스케일 오차(RTX 5060 TF32/부동소수점 결합 순서 차이 포함) 및 경보(≥55) 판정 일치율`;
    document.getElementById("cpuGpuTable").innerHTML = `
      <thead><tr><th>모델</th><th>비교 수</th><th>최대 오차 (0~100점)</th><th>평균 오차</th><th>allclose(1e-4)</th><th>경보 일치율</th><th>불일치</th></tr></thead>
      <tbody>
        ${cgp.checks.map(c => `
          <tr>
            <td><strong>${c.model}</strong></td><td>${c.n_compared.toLocaleString()} ${c.unit}</td>
            <td>${c.max_abs_diff}점</td><td>${c.mean_abs_diff}점</td>
            <td>${c.allclose_1e4 ? "TRUE" : "FALSE (TF32/FP32 미세차)"}</td>
            <td class="good-txt">${c.alert_match_pct}%</td><td>${c.alert_mismatch}</td>
          </tr>
        `).join("")}
      </tbody>`;
  }

  const d2 = vf.day02_cross_validation;
  if (d2) {
    const ns = d2.seaice_nsidc, qa = ns.qa_summary, sc = ns.seasonal_check;
    document.getElementById("nsidcSummaryBox").innerHTML =
      `• <strong>같은 자리 계절 변화</strong> (바렌츠·카라해 215행 217열): ` +
      `2023-03-15 <strong>${sc[0].ice_pct}%</strong> → 06-15 <strong>${sc[1].ice_pct}%</strong> → 09-15 <strong>${sc[2].ice_pct}%</strong> <span class="badge lvl-safe">PASS</span><br>` +
      `• <strong>0% vs 빈칸(255) QA 필터</strong> (2024-07-24 4칸): 유효 3칸 평균 <strong>${qa.correct_mean_pct}%</strong> ` +
      `(255 포함 시 <span class="warn-txt">${qa.if_include_255_pct}%</span>, 0% 누락 시 ${qa.if_drop_zero_pct}%)`;
    document.getElementById("nsidcCrossTable").innerHTML = `
      <thead><tr><th>지점</th><th>날짜</th><th>NSIDC V6</th><th>OISST icec</th><th>차이</th><th>해석</th></tr></thead>
      <tbody>
        ${ns.product_cross_check.map(r => `
          <tr>
            <td><strong>${r.location}</strong></td><td>${r.date}</td>
            <td><strong>${r.nsidc_v6_pct}%</strong></td>
            <td>${r.oisst_icec_pct != null ? r.oisst_icec_pct.toFixed(1) + "%" : "마스킹(0%)"}</td>
            <td>${r.diff_pp >= 0 ? "+" : ""}${r.diff_pp.toFixed(1)}%p</td>
            <td>${r.note}</td>
          </tr>
        `).join("")}
      </tbody>`;

    const b5 = d2.busan_5yr, tvs = b5.time_vs_space, bs = b5.summary_2024_vs_base4;
    document.getElementById("busan5yrSummaryBox").innerHTML =
      `• <strong>시간 vs 공간 변화</strong> (2024-07-24 부산 남쪽 ${tvs.base_sst_c}°C): 이튿날 <strong>${tvs.time_delta_c >= 0 ? "+" : ""}${tvs.time_delta_c}°C</strong> vs 동쪽 칸 ${tvs.space_delta_c >= 0 ? "+" : ""}${tvs.space_delta_c}°C · 육지 0°C 오기입 시 <span class="warn-txt">${tvs.zero_fill_bias_c}°C</span> 왜곡 <span class="badge lvl-safe">PASS</span><br>` +
      `• <strong>2024년 이상 고수온</strong>: 연평균 <strong>${bs.y2024_mean_c}°C</strong> (2020~23 평균 대비 <strong>${bs.mean_anomaly_c >= 0 ? "+" : ""}${bs.mean_anomaly_c}°C</strong>), ≥28°C <strong>${bs.y2024_hot28_days}일</strong> (4년 평균의 <strong>${bs.hot28_ratio}배</strong>)`;

    document.getElementById("busan5yrTable").innerHTML = `
      <thead><tr><th>연도</th><th>연평균</th><th>최고</th><th>최저</th><th>고수온(≥28°C)</th><th>≥30°C</th></tr></thead>
      <tbody>
        ${b5.yearly_2020_2024.map(r => `
          <tr${r.year === 2024 ? ' style="background:#fef2f2;font-weight:700;"' : ''}>
            <td>${r.year}</td><td>${r.mean_c.toFixed(2)}°C</td><td>${r.max_c.toFixed(2)}°C</td>
            <td>${r.min_c.toFixed(2)}°C</td><td class="${r.year === 2024 ? 'warn-txt' : ''}">${r.hot28_days}일</td><td>${r.extreme30_days}일</td>
          </tr>
        `).join("")}
      </tbody>`;

    const c5 = document.getElementById("busan5yrCanvas"), ctx5 = c5.getContext("2d");
    const W5 = c5.width, H5 = c5.height;
    ctx5.clearRect(0, 0, W5, H5);
    const pL = 42, pR = 18, pT = 22, pB = 24, cw5 = W5 - pL - pR, ch5 = H5 - pT - pB;
    const mc = b5.monthly_2024_vs_2020_2023;
    const minT = 12, maxT = 31;
    const xM = i => pL + (i / 11) * cw5, yT = v => pT + ch5 * (1 - (v - minT) / (maxT - minT));
    for (let t = 15; t <= 30; t += 5) {
      const y = yT(t);
      ctx5.strokeStyle = "#f1f5f9"; ctx5.beginPath(); ctx5.moveTo(pL, y); ctx5.lineTo(W5 - pR, y); ctx5.stroke();
      ctx5.fillStyle = "#64748b"; ctx5.font = "11px Pretendard, Malgun Gothic, sans-serif";
      ctx5.fillText(t + "°C", 6, y + 4);
    }
    const y28 = yT(28);
    ctx5.save(); ctx5.setLineDash([4, 4]); ctx5.strokeStyle = "#ea580c"; ctx5.lineWidth = 1.2;
    ctx5.beginPath(); ctx5.moveTo(pL, y28); ctx5.lineTo(W5 - pR, y28); ctx5.stroke(); ctx5.restore();
    const drawLine = (arr, color, lw, dash) => {
      ctx5.save(); ctx5.setLineDash(dash); ctx5.strokeStyle = color; ctx5.lineWidth = lw; ctx5.beginPath();
      arr.forEach((v, i) => { const x = xM(i), y = yT(v); if (i === 0) ctx5.moveTo(x, y); else ctx5.lineTo(x, y); });
      ctx5.stroke(); ctx5.restore();
    };
    drawLine(mc.map(r => r.baseline_2020_2023_c), "#64748b", 1.8, [5, 4]);
    drawLine(mc.map(r => r.y2024_c), "#dc2626", 2.4, []);
    mc.forEach((r, i) => {
      ctx5.fillStyle = "#dc2626"; ctx5.beginPath(); ctx5.arc(xM(i), yT(r.y2024_c), 3, 0, Math.PI * 2); ctx5.fill();
      ctx5.fillStyle = "#64748b"; ctx5.fillText(r.month + "월", xM(i) - 8, H5 - 6);
    });
    ctx5.fillStyle = "#334155";
    ctx5.fillText("━ 2024년 월평균 SST   ┄ 2020~2023 평균   ⋯ 고수온 28°C", pL + 4, 14);
  }
}

function scrollToMap() {
  const el = document.getElementById("mapWorkspaceWrap");
  if (el) el.scrollIntoView({ behavior: "smooth", block: "start" });
}

function activateTab(tid, anchorId) {
  document.querySelectorAll("[data-tab]").forEach(x => x.classList.toggle("active", x.dataset.tab === tid));
  document.querySelectorAll(".tab-pane").forEach(p => p.classList.toggle("active", p.id === tid));
  if (tid === "trendTab") renderTrends();
  const target = anchorId ? document.getElementById(anchorId) : document.getElementById("analysisDeck");
  if (target) target.scrollIntoView({ behavior: "smooth", block: "start" });
}

function renderEvidenceHub() {
  const vf = PAYLOAD.verification;
  const agg = vf.aggregation_and_missingness;
  const d2 = vf.day02_cross_validation;
  const cgp = vf.cpu_gpu_parity;
  const sh = vf.spatial_shift_sensitivity || [];
  const maxRawErr = Math.max(...vf.raw_audits.map(a => a.abs_diff));
  const gKorea = agg ? agg.grid_denominator_audits[0] : null;
  const gGlobal = agg ? agg.grid_denominator_audits[1] : null;
  const qa = d2 ? d2.seaice_nsidc.qa_summary : null;
  const b5 = d2 ? d2.busan_5yr.summary_2024_vs_base4 : null;
  const shMokpo = sh.find(r => r.port_id === "mokpo");
  const shIncheon = sh.find(r => r.port_id === "incheon");
  const gCheck = cgp ? cgp.checks[1] : null;

  const cards = [
    {
      num: "① 원자료 수식 검산", badge: "3/3 PASS", cls: "lvl-safe",
      val: `오차 ≤ ${maxRawErr.toFixed(3)}점`,
      desc: "목포·제주·베링 원본 NetCDF+JSON 재계산 값이 대시보드와 일치",
      tab: "auditTab", anchor: "secRawAudit",
    },
    {
      num: "② 0% vs 결측(255/NaN)", badge: "PASS", cls: "lvl-safe",
      val: qa ? `NSIDC ${qa.correct_mean_pct}% (오염 ${qa.if_include_255_pct}%)` : "검증 완료",
      desc: gGlobal ? `육지 NaN 분리 후 전구 해빙 ${gGlobal.icec_ocean_mean_pct}% (0% 제외 시 ${gGlobal.icec_if_drop_zero_pct}%)` : "",
      tab: "auditTab", anchor: "proofQaCard",
    },
    {
      num: "③ 1D 일수 vs 3D 격자×일", badge: "단위 분리", cls: "lvl-safe",
      val: gKorea ? `3D ${gKorea.high_risk_3d_pct}% (${gKorea.high_risk_grid_days_3d.toLocaleString()}건)` : "분리 완료",
      desc: "항만 1D(최대 366일)와 3D 분모 구분 · 베링 결빙기 파고 결측 164일 분기",
      tab: "auditTab", anchor: "secAggShift",
    },
    {
      num: "④ CPU vs RTX 5060 대조", badge: "99.99~100%", cls: "lvl-safe",
      val: gCheck ? `최대 Δ${gCheck.max_abs_diff}점` : "검증 완료",
      desc: gCheck ? `한반도·항만 경보 100% 일치 · 전구 55점 경계 ${gCheck.alert_mismatch}/${gCheck.n_compared.toLocaleString()}칸만 변동` : "",
      tab: "auditTab", anchor: "secCpuGpu",
    },
    {
      num: "⑤ 0.25° 이동 재시험", badge: "순위 역전 발견", cls: "lvl-warn",
      val: (shMokpo && shIncheon) ? `목포 ${shMokpo.orig_high_days}→${shMokpo.shifted_high_days} · 인천 ${shIncheon.orig_high_days}→${shIncheon.shifted_high_days}` : "재시험 완료",
      desc: "서쪽 외해 1칸 이동 시 1·2위 역전 → 단일 격자 대신 권역 단위로 해석",
      tab: "auditTab", anchor: "proofShiftCard",
    },
    {
      num: "⑥ 부산 5년 & 실제 특보", badge: "4/4 포착", cls: "lvl-safe",
      val: b5 ? `2024 고수온 ${b5.y2024_hot28_days}일 (${b5.hot28_ratio}배)` : "대조 완료",
      desc: b5 ? `2020~23 평균 대비 +${b5.mean_anomaly_c}°C 이상 고온해 · 기상특보 4건 일치` : "",
      tab: "gtTab", anchor: "analysisDeck",
    },
  ];

  const wrap = document.getElementById("evidenceCards");
  wrap.innerHTML = cards.map((c, idx) => `
    <div class="ev-card" data-evidx="${idx}">
      <div class="ev-top"><span>${c.num}</span><span class="badge ${c.cls}">${c.badge}</span></div>
      <div class="ev-val">${c.val}</div>
      <div class="ev-desc">${c.desc}</div>
    </div>
  `).join("");
  wrap.querySelectorAll(".ev-card").forEach(el => {
    const c = cards[Number(el.dataset.evidx)];
    el.addEventListener("click", () => activateTab(c.tab, c.anchor));
  });
}

function renderVerificationCharts() {
  const vf = PAYLOAD.verification;
  const d2 = vf.day02_cross_validation;
  const agg = vf.aggregation_and_missingness;

  // Chart A: 0% vs Missing (255/NaN) Distortion Bar Chart
  const cQa = document.getElementById("qaBiasCanvas");
  if (cQa && d2 && agg) {
    const ctx = cQa.getContext("2d"), W = cQa.width, H = cQa.height;
    ctx.clearRect(0, 0, W, H);
    const qa = d2.seaice_nsidc.qa_summary;
    const gGlob = agg.grid_denominator_audits[1];
    const items = [
      { lbl: "NSIDC 정확\n(유효 3칸)", v: qa.correct_mean_pct, col: "#0f4c81" },
      { lbl: "NSIDC\n0% 누락", v: qa.if_drop_zero_pct, col: "#f59e0b" },
      { lbl: "NSIDC\n255 오염", v: qa.if_include_255_pct, col: "#dc2626" },
      { lbl: "전구 OISST\n(0% 포함)", v: gGlob.icec_ocean_mean_pct, col: "#0d9488" },
      { lbl: "전구 OISST\n(0% 제외)", v: gGlob.icec_if_drop_zero_pct, col: "#e11d48" },
    ];
    const pL = 36, pR = 12, pT = 22, pB = 34, cw = W - pL - pR, ch = H - pT - pB;
    for (let g = 0; g <= 100; g += 25) {
      const y = pT + ch * (1 - g / 100);
      ctx.strokeStyle = "#f1f5f9"; ctx.beginPath(); ctx.moveTo(pL, y); ctx.lineTo(W - pR, y); ctx.stroke();
      ctx.fillStyle = "#64748b"; ctx.font = "10.5px Pretendard, Malgun Gothic, sans-serif";
      ctx.fillText(g + "%", 4, y + 3);
    }
    const slot = cw / items.length, bw = slot * 0.56;
    items.forEach((it, i) => {
      const x = pL + i * slot + (slot - bw) * 0.5;
      const bh = (it.v / 100) * ch;
      ctx.fillStyle = it.col;
      ctx.beginPath(); ctx.roundRect(x, pT + ch - bh, bw, bh, [4, 4, 0, 0]); ctx.fill();
      ctx.fillStyle = "#0f172a"; ctx.font = "700 11px Pretendard, Malgun Gothic, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(it.v.toFixed(1) + "%", x + bw / 2, pT + ch - bh - 5);
      ctx.fillStyle = "#475569"; ctx.font = "10px Pretendard, Malgun Gothic, sans-serif";
      it.lbl.split("\n").forEach((ln, li) => ctx.fillText(ln, x + bw / 2, H - 20 + li * 12));
    });
    ctx.textAlign = "left";
  }

  // Chart B: 0.25° Spatial Shift Comparison (Original vs Shifted 1D Days)
  const cSh = document.getElementById("shiftCompareCanvas");
  if (cSh && vf.spatial_shift_sensitivity) {
    const ctx = cSh.getContext("2d"), W = cSh.width, H = cSh.height;
    ctx.clearRect(0, 0, W, H);
    const rows = vf.spatial_shift_sensitivity;
    const maxV = Math.max(25, ...rows.flatMap(r => [r.orig_high_days, r.shifted_high_days])) + 4;
    const pL = 34, pR = 14, pT = 26, pB = 28, cw = W - pL - pR, ch = H - pT - pB;
    for (let k = 0; k <= 4; k++) {
      const gv = Math.round((maxV * k) / 4), y = pT + ch * (1 - gv / maxV);
      ctx.strokeStyle = "#f1f5f9"; ctx.beginPath(); ctx.moveTo(pL, y); ctx.lineTo(W - pR, y); ctx.stroke();
      ctx.fillStyle = "#64748b"; ctx.font = "10.5px Pretendard, Malgun Gothic, sans-serif";
      ctx.fillText(gv + "일", 4, y + 3);
    }
    const slot = cw / rows.length, bw = slot * 0.30;
    rows.forEach((r, i) => {
      const gx = pL + i * slot + slot * 0.16;
      const h1 = (r.orig_high_days / maxV) * ch, h2 = (r.shifted_high_days / maxV) * ch;
      ctx.fillStyle = "#94a3b8";
      ctx.beginPath(); ctx.roundRect(gx, pT + ch - h1, bw, h1, [3, 3, 0, 0]); ctx.fill();
      ctx.fillStyle = r.delta_days > 0 ? "#ea580c" : (r.delta_days < 0 ? "#0f4c81" : "#64748b");
      ctx.beginPath(); ctx.roundRect(gx + bw + 4, pT + ch - h2, bw, h2, [3, 3, 0, 0]); ctx.fill();
      ctx.textAlign = "center"; ctx.font = "700 10.5px Pretendard, Malgun Gothic, sans-serif";
      ctx.fillStyle = "#475569"; ctx.fillText(String(r.orig_high_days), gx + bw / 2, pT + ch - h1 - 4);
      ctx.fillStyle = "#0f172a"; ctx.fillText(String(r.shifted_high_days), gx + bw + 4 + bw / 2, pT + ch - h2 - 4);
      ctx.fillStyle = "#334155"; ctx.font = "600 10.5px Pretendard, Malgun Gothic, sans-serif";
      ctx.fillText(r.port_name.split("·")[0].replace("항 외해", ""), gx + bw + 2, H - 8);
    });
    ctx.textAlign = "left";
    ctx.fillStyle = "#475569"; ctx.font = "10.5px Pretendard, Malgun Gothic, sans-serif";
    ctx.fillText("■ 원래 격자 (1D 일수)   ■ 0.25° 이동 후 (증가: 주황 / 감소: 네이비)", pL + 2, 14);
  }
}

function renderTrends() {
  const regKey = STATE.mode, st = PAYLOAD.stats[regKey];
  document.getElementById("trendTitle").textContent =
    `${regKey === "korea" ? "한반도·동북아 0.25°" : "전 지구"} 366일 평균 위험도 & 경계(≥55) 비율(%)`;

  const c1 = document.getElementById("timelineCanvas"), ctx = c1.getContext("2d");
  const W = c1.width, H = c1.height;
  ctx.clearRect(0, 0, W, H);
  const padL = 42, padR = 16, padT = 22, padB = 24;
  const cw = W - padL - padR, ch = H - padT - padB;
  const n = st.daily_mean_composite.length;
  const maxY = Math.max(55, ...st.daily_mean_composite, ...st.daily_high_risk_pct) * 1.1;
  const xOf = i => padL + (i / (n - 1)) * cw, yOf = v => padT + ch * (1 - v / maxY);

  for (let k = 0; k <= 4; k++) {
    const gv = Math.round((maxY * k) / 4), y = yOf(gv);
    ctx.strokeStyle = "#f1f5f9"; ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
    ctx.fillStyle = "#64748b"; ctx.font = "11px Pretendard, Malgun Gothic, sans-serif";
    ctx.fillText(String(gv), 10, y + 4);
  }
  const plot = (arr, color, lw) => {
    ctx.beginPath();
    arr.forEach((v, i) => { const x = xOf(i), y = yOf(v); if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y); });
    ctx.strokeStyle = color; ctx.lineWidth = lw; ctx.stroke();
  };
  plot(st.daily_high_risk_pct, "#ea580c", 1.7);
  plot(st.daily_mean_composite, "#0f4c81", 1.9);
  plot(st.daily_mean_fog, "#60a5fa", 1.2);

  const cx = xOf(STATE.day);
  ctx.strokeStyle = "#dc2626"; ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.moveTo(cx, padT); ctx.lineTo(cx, padT + ch); ctx.stroke();

  const monthStarts = [0, 31, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335];
  ctx.fillStyle = "#64748b";
  monthStarts.forEach((dIdx, m) => ctx.fillText(`${m + 1}월`, xOf(dIdx), H - 6));
  ctx.fillStyle = "#334155";
  ctx.fillText("━ 평균 종합위험   ━ 경계이상 해역비율(%)   ━ 평균 해무위험", padL + 4, 14);

  const c2 = document.getElementById("monthlyCanvas"), ctx2 = c2.getContext("2d");
  const W2 = c2.width, H2 = c2.height;
  ctx2.clearRect(0, 0, W2, H2);
  const cw2 = W2 - padL - padR, ch2 = H2 - padT - padB;
  const maxM = Math.max(45, ...st.monthly.flatMap(m => [m.fog, m.wind_wave, m.thermal_ice])) * 1.15;

  for (let k = 0; k <= 4; k++) {
    const gv = Math.round((maxM * k) / 4), y = padT + ch2 * (1 - gv / maxM);
    ctx2.strokeStyle = "#f1f5f9"; ctx2.beginPath(); ctx2.moveTo(padL, y); ctx2.lineTo(W2 - padR, y); ctx2.stroke();
    ctx2.fillStyle = "#64748b"; ctx2.font = "11px Pretendard, Malgun Gothic, sans-serif";
    ctx2.fillText(String(gv), 10, y + 4);
  }
  const slotW = cw2 / 12, bw = slotW * 0.24;
  st.monthly.forEach((m, idx) => {
    const gx = padL + idx * slotW + slotW * 0.14;
    [[m.fog, "#60a5fa"], [m.wind_wave, "#f59e0b"], [m.thermal_ice, "#e11d48"]].forEach(([val, col], bi) => {
      const bh = (val / maxM) * ch2;
      ctx2.fillStyle = col;
      ctx2.fillRect(gx + bi * (bw + 2), padT + ch2 - bh, bw, bh);
    });
    ctx2.fillStyle = "#64748b";
    ctx2.fillText(`${m.month}월`, gx + bw * 0.5, H2 - 6);
  });
  ctx2.fillStyle = "#334155";
  ctx2.fillText("■ 해무 위험   ■ 강풍·풍랑   ■ 수온·해빙", padL + 4, 14);
}

// ============================================================
// 8. State Updaters & Events
// ============================================================
function refreshAll() {
  computeDualRoutes();
  renderMap();
  renderRoutePanel();
  renderPortList();
  renderPortDetail();
  renderTrends();
}

function setDay(day) {
  STATE.day = Math.max(0, Math.min(PAYLOAD.dates.length - 1, day));
  document.getElementById("daySlider").value = STATE.day;
  const dStr = PAYLOAD.dates[STATE.day];
  document.getElementById("dateBadge").textContent = dStr;
  const curMonth = Number(dStr.slice(5, 7));
  document.querySelectorAll("#monthPills button").forEach((b, i) => b.classList.toggle("active-m", i + 1 === curMonth));
  refreshAll();
}

function setMode(mode) {
  STATE.mode = mode;
  document.querySelectorAll("[data-mode]").forEach(b => b.classList.toggle("active", b.dataset.mode === mode));
  document.getElementById("globalControls").style.display = mode === "global" ? "inline-flex" : "none";
  refreshAll();
}

function setVessel(vKey) {
  STATE.vessel = vKey;
  document.querySelectorAll("[data-vessel]").forEach(b => b.classList.toggle("active", b.dataset.vessel === vKey));
  refreshAll();
}

function setLayer(layer) {
  STATE.layer = layer;
  document.querySelectorAll("[data-layer]").forEach(b => b.classList.toggle("active", b.dataset.layer === layer));
  if ((layer === "ai_pred" || layer === "ai_err") && (STATE.day < Q4_START || STATE.day > Q4_END)) {
    setDay(Q4_START + 57);
    return;
  }
  renderMap();
}

function bindEvents() {
  document.querySelectorAll("[data-mode]").forEach(b => b.addEventListener("click", () => setMode(b.dataset.mode)));
  document.querySelectorAll("[data-vessel]").forEach(b => b.addEventListener("click", () => setVessel(b.dataset.vessel)));
  document.querySelectorAll("[data-layer]").forEach(b => b.addEventListener("click", () => setLayer(b.dataset.layer)));

  document.querySelectorAll("[data-center]").forEach(b => {
    b.addEventListener("click", () => {
      STATE.center = b.dataset.center; STATE.preset = "world";
      document.getElementById("presetSelect").value = "world";
      document.querySelectorAll("[data-center]").forEach(x => x.classList.toggle("active", x.dataset.center === STATE.center));
      resetView();
    });
  });
  document.getElementById("presetSelect").addEventListener("change", e => {
    STATE.preset = e.target.value;
    const pr = GLOBAL_PRESETS[STATE.preset];
    if (pr.center) {
      STATE.center = pr.center;
      document.querySelectorAll("[data-center]").forEach(x => x.classList.toggle("active", x.dataset.center === STATE.center));
    }
    resetView();
  });
  document.getElementById("zoomInBtn").addEventListener("click", () => zoomAt(0.5, 0.5, 1 / 1.45));
  document.getElementById("zoomOutBtn").addEventListener("click", () => zoomAt(0.5, 0.5, 1.45));
  document.getElementById("zoomResetBtn").addEventListener("click", () => resetView());
  document.getElementById("smoothToggleBtn").addEventListener("click", e => {
    STATE.smooth = !STATE.smooth;
    e.target.textContent = STATE.smooth ? "보간: 부드럽게" : "보간: 격자 선명";
    renderMap();
  });

  document.getElementById("daySlider").addEventListener("input", e => setDay(Number(e.target.value)));
  document.getElementById("prevDayBtn").addEventListener("click", () => setDay(STATE.day - 1));
  document.getElementById("nextDayBtn").addEventListener("click", () => setDay(STATE.day + 1));
  document.getElementById("q4JumpBtn").addEventListener("click", () => setDay(Q4_START + 57));

  const playBtn = document.getElementById("playBtn");
  const togglePlay = () => {
    STATE.playing = !STATE.playing;
    playBtn.textContent = STATE.playing ? "정지" : "재생";
    if (STATE.timer) clearInterval(STATE.timer);
    if (STATE.playing) {
      const ms = Number(document.getElementById("speedSelect").value);
      STATE.timer = setInterval(() => setDay((STATE.day + 1) % PAYLOAD.dates.length), ms);
    }
  };
  playBtn.addEventListener("click", togglePlay);
  document.getElementById("speedSelect").addEventListener("change", () => { if (STATE.playing) { togglePlay(); togglePlay(); } });

  const monthStarts = [0, 31, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335];
  const mp = document.getElementById("monthPills");
  mp.innerHTML = monthStarts.map((d, i) => `<button data-mday="${d}">${i + 1}월</button>`).join("");
  mp.querySelectorAll("button").forEach(b => b.addEventListener("click", () => setDay(Number(b.dataset.mday))));

  document.querySelectorAll("[data-pfilter]").forEach(b => {
    b.addEventListener("click", () => {
      STATE.portFilter = b.dataset.pfilter;
      document.querySelectorAll("[data-pfilter]").forEach(x => x.classList.toggle("active", x.dataset.pfilter === STATE.portFilter));
      renderPortList();
    });
  });
  document.querySelectorAll("[data-pchart]").forEach(b => {
    b.addEventListener("click", () => {
      STATE.portChartMode = b.dataset.pchart;
      document.querySelectorAll("[data-pchart]").forEach(x => x.classList.toggle("active", x.dataset.pchart === STATE.portChartMode));
      renderPortDetail();
    });
  });

  document.querySelectorAll("[data-layout]").forEach(b => {
    b.addEventListener("click", () => {
      const lay = b.dataset.layout;
      const root = document.getElementById("appRoot");
      root.classList.toggle("view-verify-first", lay === "verify");
      root.classList.toggle("view-map-first", lay === "map");
      document.querySelectorAll("[data-layout]").forEach(x => x.classList.toggle("active", x.dataset.layout === lay));
    });
  });

  document.querySelectorAll("[data-tab]").forEach(b => {
    b.addEventListener("click", () => {
      const tid = b.dataset.tab;
      document.querySelectorAll("[data-tab]").forEach(x => x.classList.toggle("active", x.dataset.tab === tid));
      document.querySelectorAll(".tab-pane").forEach(p => p.classList.toggle("active", p.id === tid));
      if (tid === "trendTab") renderTrends();
    });
  });

  const rStart = document.getElementById("routeStart"), rEnd = document.getElementById("routeEnd");
  const opts = PAYLOAD.ports.map(p => `<option value="${p.id}">${p.region === "korea" ? "[한반도]" : "[글로벌]"} ${p.name_ko}</option>`).join("");
  rStart.innerHTML = opts; rEnd.innerHTML = opts;
  rStart.value = STATE.routeStart; rEnd.value = STATE.routeEnd;
  rStart.addEventListener("change", () => { STATE.routeStart = rStart.value; computeDualRoutes(); renderRoutePanel(); renderMap(); });
  rEnd.addEventListener("change", () => { STATE.routeEnd = rEnd.value; computeDualRoutes(); renderRoutePanel(); renderMap(); });
  document.getElementById("detourStrength").addEventListener("change", e => {
    STATE.detourStrength = Number(e.target.value);
    computeDualRoutes(); renderRoutePanel(); renderMap();
  });
  document.getElementById("showRouteCheck").addEventListener("change", e => { STATE.showRoute = e.target.checked; renderMap(); });

  const mapCanvas = document.getElementById("mapCanvas"), tooltip = document.getElementById("mapTooltip");
  let drag = null;
  let justDragged = false;
  let rafPan = 0;

  const updateTooltipAt = e => {
    const rect = mapCanvas.getBoundingClientRect();
    const rx = (e.clientX - rect.left) / rect.width, ry = (e.clientY - rect.top) / rect.height;
    const b = STATE.viewBounds;
    if (!b) return;
    const lon = b.lonMin + rx * (b.lonMax - b.lonMin), lat = b.latMax - ry * (b.latMax - b.latMin);
    const lon360 = ((lon % 360) + 360) % 360;
    const kg = PAYLOAD.grids.korea;
    const useKoreaHiRes =
      STATE.mode === "korea" ||
      ((b.lonMax - b.lonMin) < 160 && lat >= kg.lat[0] && lat <= kg.lat[kg.n_lat - 1] && lon360 >= kg.lon[0] && lon360 <= kg.lon[kg.n_lon - 1]);
    const gKey = useKoreaHiRes ? "korea" : "global";
    const g = PAYLOAD.grids[gKey];
    const iy = Math.max(0, Math.min(g.n_lat - 1, Math.round((lat - g.lat[0]) / (g.lat[g.n_lat - 1] - g.lat[0]) * (g.n_lat - 1))));
    const ix = gKey === "global"
      ? Math.max(0, Math.min(g.n_lon - 1, Math.floor((lon360 / 360.0) * g.n_lon) % g.n_lon))
      : Math.max(0, Math.min(g.n_lon - 1, Math.round((lon360 - g.lon[0]) / (g.lon[g.n_lon - 1] - g.lon[0]) * (g.n_lon - 1))));

    const comp = getVesselCompositeCell(gKey, STATE.day, iy, ix);
    const dispLon = formatLonLabel(lon);
    const dispLat = lat >= 0 ? `${lat.toFixed(1)}°N` : `${(-lat).toFixed(1)}°S`;

    if (comp === null) {
      tooltip.innerHTML = `<strong>${dispLat}, ${dispLon}</strong><br/><span class="muted">육지 (해상 통행 불가)</span>`;
    } else {
      const fog = decodeVal(gKey, "fog", STATE.day, iy, ix);
      const ww = decodeVal(gKey, "wind_wave", STATE.day, iy, ix);
      const ti = decodeVal(gKey, "thermal_ice", STATE.day, iy, ix);
      const sst = decodeVal(gKey, "sst", STATE.day, iy, ix);
      const dt = decodeVal(gKey, "dt", STATE.day, iy, ix);
      const aiP = decodeVal(gKey, "ai_pred", STATE.day, iy, ix);
      const lvl = riskLevelInfo(comp);
      const aiRow = aiP !== null ? `<br/>AI 익일예측(표준): <strong>${aiP.toFixed(1)}</strong>` : "";
      tooltip.innerHTML =
        `<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:4px;"><strong>${dispLat}, ${dispLon}</strong><span class="badge ${lvl.cls}">${lvl.label} ${comp.toFixed(1)}</span></div>` +
        `해무 <strong>${fog.toFixed(1)}</strong> · 풍랑 <strong>${ww.toFixed(1)}</strong> · 열/빙 <strong>${ti.toFixed(1)}</strong><br/>` +
        `SST <strong>${sst.toFixed(1)}°C</strong> · 해기차 <strong>${dt >= 0 ? "+" : ""}${dt.toFixed(1)}°C</strong>${aiRow}`;
    }
    tooltip.style.display = "block";
    tooltip.style.left = Math.min(rect.width - 230, Math.max(8, e.clientX - rect.left + 14)) + "px";
    tooltip.style.top = Math.min(rect.height - 108, Math.max(8, e.clientY - rect.top + 14)) + "px";
  };

  mapCanvas.addEventListener("pointerdown", e => {
    if (e.button !== 0) return;
    const b = getViewBounds();
    drag = {
      pointerId: e.pointerId,
      startX: e.clientX,
      startY: e.clientY,
      startBounds: { ...b },
      moved: false,
    };
    mapCanvas.setPointerCapture(e.pointerId);
    mapCanvas.classList.add("dragging");
  });

  mapCanvas.addEventListener("pointermove", e => {
    if (drag && e.pointerId === drag.pointerId) {
      const dx = e.clientX - drag.startX, dy = e.clientY - drag.startY;
      if (!drag.moved && Math.hypot(dx, dy) > 4) {
        drag.moved = true;
        tooltip.style.display = "none";
      }
      if (drag.moved) {
        const rect = mapCanvas.getBoundingClientRect();
        const sb = drag.startBounds;
        const dLon = -(dx / rect.width) * (sb.lonMax - sb.lonMin);
        const dLat = (dy / rect.height) * (sb.latMax - sb.latMin);
        STATE.view[STATE.mode] = clampBounds(STATE.mode, {
          lonMin: sb.lonMin + dLon,
          lonMax: sb.lonMax + dLon,
          latMin: sb.latMin + dLat,
          latMax: sb.latMax + dLat,
        });
        if (!rafPan) {
          rafPan = requestAnimationFrame(() => { rafPan = 0; renderMap(); });
        }
      }
      return;
    }
    updateTooltipAt(e);
  });

  const endDrag = e => {
    if (!drag || e.pointerId !== drag.pointerId) return;
    if (drag.moved) justDragged = true;
    drag = null;
    mapCanvas.classList.remove("dragging");
    if (mapCanvas.hasPointerCapture(e.pointerId)) mapCanvas.releasePointerCapture(e.pointerId);
  };
  mapCanvas.addEventListener("pointerup", endDrag);
  mapCanvas.addEventListener("pointercancel", endDrag);
  mapCanvas.addEventListener("pointerleave", () => { if (!drag) tooltip.style.display = "none"; });

  mapCanvas.addEventListener("wheel", e => {
    e.preventDefault();
    const rect = mapCanvas.getBoundingClientRect();
    const rx = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const ry = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
    const factor = e.deltaY > 0 ? 1.18 : (1 / 1.18);
    zoomAt(rx, ry, factor);
    updateTooltipAt(e);
  }, { passive: false });

  mapCanvas.addEventListener("dblclick", e => {
    e.preventDefault();
    const rect = mapCanvas.getBoundingClientRect();
    const rx = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const ry = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
    zoomAt(rx, ry, 1 / 1.8);
  });

  mapCanvas.addEventListener("click", e => {
    if (justDragged) { justDragged = false; return; }
    const rect = mapCanvas.getBoundingClientRect();
    const rx = (e.clientX - rect.left) / rect.width, ry = (e.clientY - rect.top) / rect.height;
    const cx = rx * mapCanvas.width;
    const cy = ry * mapCanvas.height;
    const b = STATE.viewBounds;
    let bestPort = null, bestD = 26;
    for (const p of PAYLOAD.ports) {
      const d = Math.hypot(cx - lonToViewX(p.lon, b, mapCanvas.width), cy - latToViewY(p.lat, b, mapCanvas.height));
      if (d < bestD) { bestD = d; bestPort = p; }
    }
    if (bestPort) {
      STATE.selectedSpot = null;
      STATE.selectedPortId = bestPort.id;
      renderPortList(); renderPortDetail(); renderMap();
      return;
    }
    // 임의의 바다 위치 클릭 시 해당 격자의 위험 계산값 표시
    const lon = b.lonMin + rx * (b.lonMax - b.lonMin), lat = b.latMax - ry * (b.latMax - b.latMin);
    const lon360 = ((lon % 360) + 360) % 360;
    const kg = PAYLOAD.grids.korea;
    const useKoreaHiRes =
      STATE.mode === "korea" ||
      ((b.lonMax - b.lonMin) < 160 && lat >= kg.lat[0] && lat <= kg.lat[kg.n_lat - 1] && lon360 >= kg.lon[0] && lon360 <= kg.lon[kg.n_lon - 1]);
    const gKey = useKoreaHiRes ? "korea" : "global";
    const g = PAYLOAD.grids[gKey];
    const iy = Math.max(0, Math.min(g.n_lat - 1, Math.round((lat - g.lat[0]) / (g.lat[g.n_lat - 1] - g.lat[0]) * (g.n_lat - 1))));
    const ix = gKey === "global"
      ? Math.max(0, Math.min(g.n_lon - 1, Math.floor((lon360 / 360.0) * g.n_lon) % g.n_lon))
      : Math.max(0, Math.min(g.n_lon - 1, Math.round((lon360 - g.lon[0]) / (g.lon[g.n_lon - 1] - g.lon[0]) * (g.n_lon - 1))));
    if (decodeVal(gKey, "composite", STATE.day, iy, ix) !== null) {
      STATE.selectedSpot = { lat: g.lat[iy], lon: g.lon[ix], gridKey: gKey, iy, ix };
      renderMap();
    }
  });

  const bindSeek = (cid, pL, pR) => {
    const el = document.getElementById(cid);
    el.addEventListener("click", e => {
      const r = el.getBoundingClientRect();
      const x = ((e.clientX - r.left) / r.width) * el.width;
      setDay(Math.round(Math.max(0, Math.min(1, (x - pL) / (el.width - pL - pR))) * (PAYLOAD.dates.length - 1)));
    });
  };
  bindSeek("portChartCanvas", 42, 12);
  bindSeek("timelineCanvas", 42, 16);

  window.addEventListener("keydown", e => {
    if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement.tagName)) return;
    if (e.key === "ArrowLeft") { e.preventDefault(); setDay(STATE.day - 1); }
    else if (e.key === "ArrowRight") { e.preventDefault(); setDay(STATE.day + 1); }
    else if (e.key === " ") { e.preventDefault(); togglePlay(); }
  });
}

// ============================================================
// 9. Boot
// ============================================================
async function init() {
  const lt = document.getElementById("loadingText");
  for (const gKey of ["global", "korea"]) {
    const g = PAYLOAD.grids[gKey];
    for (const lKey of Object.keys(g.layers)) {
      lt.textContent = `격자 데이터 복원 중 (${gKey === "global" ? "전 지구" : "한반도 0.25°"} · ${lKey})`;
      STATE.decoded[gKey][lKey] = await decodeLayer(g.layers[lKey], g.n_t, g.n_lat, g.n_lon);
    }
  }

  lt.textContent = "0.25° 전 지구 고정밀 해안선 마스크 복원 중...";
  await buildLandMask025();

  const k1 = PAYLOAD.ai.spatial_models.korea_t1;
  const g1 = PAYLOAD.ai.spatial_models.global_t1;
  const pt1 = PAYLOAD.ai.port_models.t1;
  document.getElementById("headerKpis").innerHTML = `
    <div class="metric-item"><span>한반도 AI (t+1)</span><strong class="good">RMSE ${k1.ai.composite_risk.rmse.toFixed(2)} (+${k1.improvement.composite_risk.rmse_reduction_pct.toFixed(1)}%)</strong></div>
    <div class="metric-item"><span>전 지구 AI (t+1)</span><strong class="good">RMSE ${g1.ai.composite_risk.rmse.toFixed(2)} (+${g1.improvement.composite_risk.rmse_reduction_pct.toFixed(1)}%)</strong></div>
    <div class="metric-item"><span>항만 파고 80% 구간</span><strong>RMSE ${pt1.ai.wave_m.rmse.toFixed(2)}m · 포함 ${pt1.ai.wave_m.coverage_80_pct}%</strong></div>
    <div class="metric-item"><span>원자료 검산</span><strong class="good">3/3 PASS</strong></div>
  `;

  bindEvents();
  renderEvidenceHub();
  renderAiAndDiagnosis();
  renderGroundTruthAndTop10();
  renderAuditAndSensitivity();
  renderVerificationCharts();
  setMode("global");
  setDay(190);
  document.getElementById("loadingOverlay").style.display = "none";
}

init().catch(err => {
  document.getElementById("loadingText").textContent = "초기화 오류: " + err.message;
  console.error(err);
});
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
