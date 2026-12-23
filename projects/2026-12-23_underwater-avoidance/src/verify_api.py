"""Self-verification script for Phase 4: checks FastAPI endpoints (/api/health, /api/metrics, /api/samples, /api/infer)."""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path


def get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=30) as resp:
        assert resp.status == 200, f"GET {url} returned {resp.status}"
        return json.loads(resp.read().decode("utf-8"))


def post_multipart(url: str, fields: dict[str, str]) -> dict:
    boundary = "----AvoidanceVerifyBoundary7MA4YWxkTrZu0gW"
    lines = []
    for k, v in fields.items():
        lines.append(f"--{boundary}")
        lines.append(f'Content-Disposition: form-data; name="{k}"')
        lines.append("")
        lines.append(str(v))
    lines.append(f"--{boundary}--")
    body = "\r\n".join(lines).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        assert resp.status == 200, f"POST {url} returned {resp.status}"
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    base = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"

    # 1. Index HTML
    with urllib.request.urlopen(f"{base}/", timeout=15) as r:
        assert r.status == 200
        html = r.read().decode("utf-8")
        assert "2.5D 수중 장애물 회피" in html
    print("[OK] GET / -> 200 HTML")

    # 2. Health
    health = get_json(f"{base}/api/health")
    assert health["status"] == "ok"
    print(f"[OK] GET /api/health -> device={health['device']} samples={health['samples_count']}")

    # 3. Metrics
    metrics = get_json(f"{base}/api/metrics")
    assert "segmentation" in metrics and "avoidance_comparison" in metrics and "benchmark" in metrics
    print(f"[OK] GET /api/metrics -> mIoU={metrics['segmentation']['miou_pct']}% FP16={metrics['benchmark']['fp16']['fps']} FPS")

    # 4. Samples
    samples = get_json(f"{base}/api/samples")["samples"]
    assert len(samples) >= 4
    print(f"[OK] GET /api/samples -> {len(samples)} curated samples")

    # 5. Infer on first sample (default params)
    s0 = samples[0]["id"]
    inf1 = post_multipart(
        f"{base}/api/infer",
        {"sample_id": s0, "gamma": "2.0", "stop_threshold": "0.55", "ema_alpha": "0.35"},
    )
    assert inf1["mode"] == "image"
    assert all(k in inf1["views"] for k in ("segmentation", "depth", "risk", "hud"))
    print(
        f"[OK] POST /api/infer ({s0}, gamma=2.0) -> status={inf1['command']['status']} "
        f"center_risk={inf1['command']['center_risk']} recompute={inf1['timings']['recompute_ms']}ms"
    )

    # 6. Cached slider recalculation (gamma=3.2, stop=0.35)
    inf2 = post_multipart(
        f"{base}/api/infer",
        {"cache_key": inf1["cache_key"], "gamma": "3.2", "stop_threshold": "0.35", "ema_alpha": "0.20"},
    )
    assert inf2["mode"] == "image"
    print(
        f"[OK] POST /api/infer (cached slider gamma=3.2) -> status={inf2['command']['status']} "
        f"center_risk={inf2['command']['center_risk']} recompute={inf2['timings']['recompute_ms']}ms"
    )

    # 7. Sequence EMA endpoint
    seq = get_json(f"{base}/api/sequence-demo?ema_alpha=0.25")
    assert len(seq["frames"]) >= 8
    print(f"[OK] GET /api/sequence-demo -> jitter_reduction={seq['jitter_reduction_pct']}%")

    # 8. Full 110 TEST images gallery + inference on any test stem
    ti = get_json(f"{base}/api/test-images?category=all&page=1&page_size=12")
    assert ti["total_all"] == 110 and len(ti["items"]) == 12
    t0 = ti["items"][0]["id"]
    inf_test = post_multipart(f"{base}/api/infer", {"sample_id": t0, "gamma": "2.0", "stop_threshold": "0.55"})
    assert inf_test["mode"] == "image"
    print(f"[OK] GET /api/test-images -> {ti['total_all']} images, infer({t0})={inf_test['command']['status']}")

    print("[ALL API CHECKS PASSED]")


if __name__ == "__main__":
    main()
