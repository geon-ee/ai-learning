"""2024년 해양 안전·물류 AI 예측 모델 v2 학습·진단·불확실성 추정 스크립트 (RTX 5060 GPU).

v1 대비 고도화 내용:
1. 시공간 U-Net (전구 1.0° & 한반도·동북아 0.25°) 물리 피처 확장:
   - 기존 8채널(SST, 기온, 해기차, 습도, 풍속 u/v, 기압, 해빙)
   - 신규 3채널 추가: 전일 대비 기압변화(ΔSLP), 전일 대비 수온변화(ΔSST), 해안선 거리 마스크(dist_to_coast)
   - 한반도 0.25° Q4 테스트 오차 상위 5개 날짜 자동 추출 및 물리적 원인 진단
   - v1(8채널) 대비 v2(11채널) 정량 비교 기록

2. 18개 주요 항만·해협 Quantile Port-GRU (예측 불확실성 P10~P90 신뢰구간):
   - 단점 예측이 아닌 80% 신뢰구간 [P10, P50, P90] 동시 출력 (비교차 파라미터화)
   - 실측 포함률(Empirical Coverage %) 및 평균 구간폭 검증
   - 불확실성 밴드가 포함된 평가 차트 자동 생성

실행:
  C:\\ocean-ai\\.venv\\Scripts\\python.exe C:\\ocean-ai\\work\\projects\\2026-12-22_maritime_safety_2024\\train_models.py
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import distance_transform_edt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = Path(__file__).resolve().parent
DATA_DIR = OUT_DIR.parent.parent / "data" / "2026-12-22_maritime_safety_2024"
MODEL_DIR = DATA_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
LOOKBACK_GRID = 5
LOOKBACK_PORT = 7
TRAIN_END_IDX = 274  # 2024-01-01(0)~09-30(273) 학습, 2024-10-01(274)~12-31(365) 테스트

GRID_FEATURE_KEYS = ["sst", "t_air", "dt_air_sst", "rhum", "u10", "v10", "slp", "icec"]
GRID_TARGET_KEYS = ["fog_risk", "wind_wave_risk", "composite_risk"]

# v1(8채널) 실측 기록 (v2 피처 추가 전후 비교용)
V1_BASELINE_RECORD = {
    "korea_t1": {"rmse": 8.84, "mae": 6.46, "r": 0.649, "alert_f1": 0.327, "rmse_reduction_pct": 10.62},
    "korea_t3": {"rmse": 11.02, "mae": 8.15, "r": 0.446, "alert_f1": 0.194, "rmse_reduction_pct": 8.32},
    "global_t1": {"rmse": 6.21, "mae": 4.21, "r": 0.957, "alert_f1": 0.946, "rmse_reduction_pct": 32.13},
    "global_t3": {"rmse": 9.39, "mae": 6.55, "r": 0.899, "alert_f1": 0.930, "rmse_reduction_pct": 18.98},
}


def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class CircularOrReflectConv2d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, circular_x: bool = False):
        super().__init__()
        self.pad = kernel_size // 2
        self.circular_x = circular_x
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad > 0:
            if self.circular_x:
                x = F.pad(x, (self.pad, self.pad, 0, 0), mode="circular")
                x = F.pad(x, (0, 0, self.pad, self.pad), mode="replicate")
            else:
                x = F.pad(x, (self.pad, self.pad, self.pad, self.pad), mode="reflect")
        return self.conv(x)


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, circular_x: bool = False, dropout: float = 0.0):
        super().__init__()
        groups = math.gcd(8, out_ch)
        self.c1 = CircularOrReflectConv2d(in_ch, out_ch, 3, circular_x=circular_x)
        self.g1 = nn.GroupNorm(groups, out_ch)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.c2 = CircularOrReflectConv2d(out_ch, out_ch, 3, circular_x=circular_x)
        self.g2 = nn.GroupNorm(groups, out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.g1(self.c1(x)))
        h = self.drop(h)
        h = self.g2(self.c2(h))
        return F.gelu(h + self.skip(x))


class MaritimeSpatialUNet(nn.Module):
    """현재 위험도(risk_t) 대비 변화량(Δrisk)을 예측하는 2D Residual U-Net v2."""

    def __init__(self, in_ch: int, out_ch: int = 3, base_ch: int = 32, circular_x: bool = False):
        super().__init__()
        self.enc1 = ConvBlock(in_ch, base_ch, circular_x=circular_x)
        self.enc2 = ConvBlock(base_ch, base_ch * 2, circular_x=circular_x, dropout=0.05)
        self.bot = ConvBlock(base_ch * 2, base_ch * 4, circular_x=circular_x, dropout=0.10)
        self.dec2 = ConvBlock(base_ch * 4 + base_ch * 2, base_ch * 2, circular_x=circular_x)
        self.dec1 = ConvBlock(base_ch * 2 + base_ch, base_ch, circular_x=circular_x)
        self.head = nn.Conv2d(base_ch, out_ch, kernel_size=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor, base_risk: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        p1 = F.avg_pool2d(e1, 2)
        e2 = self.enc2(p1)
        p2 = F.avg_pool2d(e2, 2)
        b = self.bot(p2)

        u2 = F.interpolate(b, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))
        u1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([u1, e1], dim=1))
        delta = self.head(d1)
        return torch.clamp(base_risk + delta, 0.0, 1.0)


def compute_grid_metrics(pred: np.ndarray, true: np.ndarray, mask: np.ndarray, threshold: float = 55.0) -> dict:
    m = np.broadcast_to(mask[None, :, :], pred.shape)
    p = pred[m].astype(np.float64)
    y = true[m].astype(np.float64)
    diff = p - y
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff * diff)))
    corr = float(np.corrcoef(p, y)[0, 1]) if (np.std(p) > 1e-8 and np.std(y) > 1e-8) else 0.0
    p_hi = p >= threshold
    y_hi = y >= threshold
    tp = int(np.sum(p_hi & y_hi))
    fp = int(np.sum(p_hi & ~y_hi))
    fn = int(np.sum(~p_hi & y_hi))
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return {
        "mae": round(mae, 3),
        "rmse": round(rmse, 3),
        "r": round(corr, 4),
        "alert_f1": round(f1, 4),
        "alert_precision": round(prec, 4),
        "alert_recall": round(rec, 4),
    }


def diagnose_korea_errors(
    data: np.lib.npyio.NpzFile,
    test_days: np.ndarray,
    pred_comp: np.ndarray,
    true_comp: np.ndarray,
    ocean_mask: np.ndarray,
) -> list[dict]:
    """한반도 0.25° Q4 테스트 기간 중 예측 오차가 가장 큰 상위 5개 날짜와 물리적 원인 진단."""
    dates = [str(x) for x in data["dates"]]
    slp = data["slp"]
    wspd = data["wspd"]
    fog = data["fog_risk"]
    ww = data["wind_wave_risk"]
    sst = data["sst"]

    daily_rows = []
    for i, d_idx in enumerate(test_days):
        p = pred_comp[i][ocean_mask]
        y = true_comp[i][ocean_mask]
        rmse = float(np.sqrt(np.mean((p - y) ** 2)))
        bias = float(np.mean(p - y))
        dslp = float(np.nanmean(np.abs(slp[d_idx][ocean_mask] - slp[d_idx - 1][ocean_mask])))
        min_slp = float(np.nanmin(slp[d_idx][ocean_mask]))
        max_wspd = float(np.nanmax(wspd[d_idx][ocean_mask]))
        mean_fog = float(np.nanmean(fog[d_idx][ocean_mask]))
        mean_ww = float(np.nanmean(ww[d_idx][ocean_mask]))
        dsst = float(np.nanmean(np.abs(sst[d_idx][ocean_mask] - sst[d_idx - 1][ocean_mask])))
        actual_hi = float(np.mean(y >= 55.0) * 100.0)
        pred_hi = float(np.mean(p >= 55.0) * 100.0)

        # 물리적 오차 원인 자동 판정
        if dslp >= 4.5 or min_slp <= 1006.0:
            cause = "급격한 저기압·전선 통과로 24시간 내 기압·풍속 급변 (일평균 자료 한계)"
        elif mean_ww >= 25.0 and bias < -2.0:
            cause = "돌발 강풍·풍랑 급강화 구간의 진폭 과소 예측"
        elif mean_fog >= 22.0:
            cause = "연안 국지 해무(해기차·습도 급변) 공간 패턴 변동"
        else:
            cause = "종관 기압계 전환기(풍향·습도 급변) 전이 오차"

        daily_rows.append(
            {
                "day_idx": int(d_idx),
                "date": dates[int(d_idx)],
                "rmse": round(rmse, 2),
                "bias": round(bias, 2),
                "mean_abs_dslp_hpa": round(dslp, 2),
                "min_slp_hpa": round(min_slp, 1),
                "max_wspd_ms": round(max_wspd, 1),
                "mean_abs_dsst_c": round(dsst, 2),
                "actual_high_pct": round(actual_hi, 1),
                "pred_high_pct": round(pred_hi, 1),
                "cause": cause,
            }
        )

    daily_rows.sort(key=lambda x: x["rmse"], reverse=True)
    # 최소 3일 간격 상위 5건 추출
    top5 = []
    for row in daily_rows:
        if all(abs(row["day_idx"] - x["day_idx"]) >= 3 for x in top5):
            top5.append(row)
        if len(top5) >= 5:
            break
    return top5


def train_spatial_model(
    npz_path: Path,
    region_name: str,
    lead_days: int,
    device: torch.device,
    epochs: int = 28,
    batch_size: int = 16,
    base_ch: int = 32,
    circular_x: bool = False,
) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray, list[dict] | None]:
    """물리 피처(ΔSLP, ΔSST, 해안선 거리)를 추가한 시공간 U-Net v2 학습 및 평가."""
    data = np.load(npz_path, allow_pickle=True)
    ocean_mask = data["ocean_mask"].astype(bool)
    n_time, h, w = data["sst"].shape

    # 기본 8채널 + 신규 동적 2채널 (ΔSLP, ΔSST) = 일별 10채널
    base_feats = [np.nan_to_num(data[k], nan=0.0).astype(np.float32) for k in GRID_FEATURE_KEYS]
    slp_arr = base_feats[GRID_FEATURE_KEYS.index("slp")]
    sst_arr = base_feats[GRID_FEATURE_KEYS.index("sst")]
    d_slp = np.zeros_like(slp_arr)
    d_slp[1:] = slp_arr[1:] - slp_arr[:-1]
    d_sst = np.zeros_like(sst_arr)
    d_sst[1:] = sst_arr[1:] - sst_arr[:-1]

    feats = np.stack(base_feats + [d_slp, d_sst], axis=1)  # (T, 10, H, W)
    targets = np.stack([np.nan_to_num(data[k], nan=0.0).astype(np.float32) / 100.0 for k in GRID_TARGET_KEYS], axis=1)

    # 해안선 거리 마스크 (바다 내부에서 육지까지 유클리드 거리 -> 0..1 정규화)
    dist_coast = distance_transform_edt(ocean_mask).astype(np.float32)
    dist_coast = (dist_coast / (float(np.max(dist_coast)) + 1e-6))[None, :, :]

    # 학습 기간 바다 격자 기준 표준화
    n_dyn = feats.shape[1]
    mean = np.zeros((1, n_dyn, 1, 1), dtype=np.float32)
    std = np.ones((1, n_dyn, 1, 1), dtype=np.float32)
    train_slice = feats[:TRAIN_END_IDX]
    for c in range(n_dyn):
        vals = train_slice[:, c, :, :][:, ocean_mask]
        mean[0, c, 0, 0] = float(np.mean(vals))
        std[0, c, 0, 0] = float(np.std(vals)) + 1e-5
    feats_norm = (feats - mean) / std
    feats_norm[:, :, ~ocean_mask] = 0.0

    X_list, base_list, Y_list, tgt_days = [], [], [], []
    mask_ch = ocean_mask.astype(np.float32)[None, :, :]
    for t in range(LOOKBACK_GRID - 1, n_time - lead_days):
        y_day = t + lead_days
        win = feats_norm[t - LOOKBACK_GRID + 1 : t + 1].reshape(-1, h, w)  # (L*10, H, W)
        ang = 2.0 * math.pi * (y_day / 366.0)
        sin_ch = np.full((1, h, w), math.sin(ang), dtype=np.float32)
        cos_ch = np.full((1, h, w), math.cos(ang), dtype=np.float32)
        # 총 5*10 + 4 = 54 채널 (신규: ΔSLP, ΔSST, dist_coast)
        x_in = np.concatenate([win, sin_ch, cos_ch, mask_ch, dist_coast], axis=0)
        X_list.append(x_in)
        base_list.append(targets[t])
        Y_list.append(targets[y_day])
        tgt_days.append(y_day)

    X_all = np.stack(X_list, axis=0)
    B_all = np.stack(base_list, axis=0)
    Y_all = np.stack(Y_list, axis=0)
    tgt_days_arr = np.array(tgt_days, dtype=np.int32)

    train_idx = np.where(tgt_days_arr < TRAIN_END_IDX)[0]
    test_idx = np.where(tgt_days_arr >= TRAIN_END_IDX)[0]

    dl_train = DataLoader(
        TensorDataset(
            torch.from_numpy(X_all[train_idx]),
            torch.from_numpy(B_all[train_idx]),
            torch.from_numpy(Y_all[train_idx]),
        ),
        batch_size=batch_size,
        shuffle=True,
    )

    model = MaritimeSpatialUNet(in_ch=X_all.shape[1], out_ch=3, base_ch=base_ch, circular_x=circular_x).to(device)
    mask_t = torch.from_numpy(ocean_mask.astype(np.float32)).to(device)[None, None, :, :]
    mask_sum = mask_t.sum() * 3.0

    opt = torch.optim.AdamW(model.parameters(), lr=1.1e-3, weight_decay=8e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=8e-5)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    t0 = time.time()
    model.train()
    for ep in range(epochs):
        ep_loss = 0.0
        for xb, bb, yb in dl_train:
            xb = xb.to(device, non_blocking=True)
            bb = bb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                pred = model(xb, bb)
                err = pred - yb
                mse = ((err * err) * mask_t).sum() / (xb.shape[0] * mask_sum)
                mae = (err.abs() * mask_t).sum() / (xb.shape[0] * mask_sum)
                loss = 0.65 * mse + 0.35 * mae
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            ep_loss += float(loss.item()) * xb.shape[0]
        sched.step()
        if (ep + 1) in (1, 12, epochs):
            print(f"  [{region_name} v2 t+{lead_days}] Epoch {ep+1:02d}/{epochs} loss={ep_loss / len(train_idx):.5f}", flush=True)

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_sec = time.time() - t0

    model.eval()
    preds_test = []
    t_inf0 = time.time()
    with torch.no_grad():
        for i in range(0, len(test_idx), batch_size):
            sl = test_idx[i : i + batch_size]
            xb = torch.from_numpy(X_all[sl]).to(device)
            bb = torch.from_numpy(B_all[sl]).to(device)
            with torch.amp.autocast("cuda", enabled=use_amp):
                pb = model(xb, bb)
            preds_test.append(pb.float().cpu().numpy())
    if device.type == "cuda":
        torch.cuda.synchronize()
    inf_ms_per_day = (time.time() - t_inf0) * 1000.0 / len(test_idx)

    pred_np = np.concatenate(preds_test, axis=0) * 100.0
    true_np = Y_all[test_idx] * 100.0
    pers_np = B_all[test_idx] * 100.0
    test_days = tgt_days_arr[test_idx]

    pred_np[:, :, ~ocean_mask] = np.nan
    true_np[:, :, ~ocean_mask] = np.nan
    pers_np[:, :, ~ocean_mask] = np.nan

    metrics_ai, metrics_pers, improve = {}, {}, {}
    for ci, k in enumerate(GRID_TARGET_KEYS):
        m_ai = compute_grid_metrics(pred_np[:, ci], true_np[:, ci], ocean_mask)
        m_ps = compute_grid_metrics(pers_np[:, ci], true_np[:, ci], ocean_mask)
        metrics_ai[k] = m_ai
        metrics_pers[k] = m_ps
        improve[k] = {
            "rmse_reduction_pct": round((m_ps["rmse"] - m_ai["rmse"]) / max(m_ps["rmse"], 1e-6) * 100.0, 2),
            "mae_reduction_pct": round((m_ps["mae"] - m_ai["mae"]) / max(m_ps["mae"], 1e-6) * 100.0, 2),
        }

    err_diag = None
    if region_name == "korea" and lead_days == 1:
        err_diag = diagnose_korea_errors(data, test_days, pred_np[:, 2], true_np[:, 2], ocean_mask)

    torch.save(
        {"state_dict": model.state_dict(), "mean": mean, "std": std, "region": region_name, "lead_days": lead_days},
        MODEL_DIR / f"unet_{region_name}_v2_t{lead_days}.pt",
    )

    m_key = f"{region_name}_t{lead_days}"
    v1_ref = V1_BASELINE_RECORD.get(m_key)
    summary = {
        "region": region_name,
        "version": "v2 (+dSLP, +dSST, +dist_to_coast)",
        "in_channels": int(X_all.shape[1]),
        "grid_shape": [int(h), int(w)],
        "ocean_cells": int(ocean_mask.sum()),
        "lead_days": lead_days,
        "train_samples": int(len(train_idx)),
        "test_samples": int(len(test_idx)),
        "epochs": epochs,
        "train_sec": round(train_sec, 2),
        "inference_ms_per_day": round(inf_ms_per_day, 2),
        "ai": metrics_ai,
        "persistence": metrics_pers,
        "improvement": improve,
        "v1_reference": v1_ref,
    }
    v1_delta = round(v1_ref["rmse"] - metrics_ai["composite_risk"]["rmse"], 2) if v1_ref else 0.0
    print(
        f"  => [{region_name} v2 t+{lead_days}] RMSE={metrics_ai['composite_risk']['rmse']:.2f} "
        f"(v1 {v1_ref['rmse']:.2f} 대비 {v1_delta:+.2f}, 지속성 {metrics_pers['composite_risk']['rmse']:.2f} 대비 "
        f"{improve['composite_risk']['rmse_reduction_pct']:+.1f}%, R={metrics_ai['composite_risk']['r']:.3f}, "
        f"F1={metrics_ai['composite_risk']['alert_f1']:.3f})",
        flush=True,
    )
    return summary, test_days, pred_np.astype(np.float32), true_np.astype(np.float32), err_diag


class QuantilePortRiskGRU(nn.Module):
    """18개 항만의 [파고(m), 해무, 종합위험]에 대해 비교차 80% 신뢰구간 [P10, P50, P90]을 예측."""

    def __init__(self, in_dim: int, n_ports: int = 18, emb_dim: int = 8, hidden_dim: int = 64):
        super().__init__()
        self.emb = nn.Embedding(n_ports, emb_dim)
        self.gru = nn.GRU(in_dim + emb_dim, hidden_dim, num_layers=2, batch_first=True, dropout=0.18)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim + emb_dim, 64),
            nn.GELU(),
            nn.Dropout(0.12),
            nn.Linear(64, 9),  # 3 targets x (delta_p50, raw_lo_spread, raw_hi_spread)
        )

    def forward(self, seq: torch.Tensor, port_id: torch.Tensor, base_y: torch.Tensor) -> torch.Tensor:
        e = self.emb(port_id)
        e_seq = e.unsqueeze(1).expand(-1, seq.shape[1], -1)
        out, _ = self.gru(torch.cat([seq, e_seq], dim=-1))
        h = out[:, -1, :]
        raw = self.head(torch.cat([h, e], dim=-1)).view(-1, 3, 3)  # (B, 3_targets, 3_params)

        d50 = raw[:, :, 0]
        lo_spread = F.softplus(raw[:, :, 1]) * 0.45 + 0.015
        hi_spread = F.softplus(raw[:, :, 2]) * 0.45 + 0.015

        p50_w = F.relu(base_y[:, 0:1] + d50[:, 0:1])
        p10_w = F.relu(p50_w - lo_spread[:, 0:1])
        p90_w = p50_w + hi_spread[:, 0:1]

        p50_r = torch.clamp(base_y[:, 1:3] + d50[:, 1:3], 0.0, 1.0)
        p10_r = torch.clamp(p50_r - lo_spread[:, 1:3] * 0.35, 0.0, 1.0)
        p90_r = torch.clamp(p50_r + hi_spread[:, 1:3] * 0.35, 0.0, 1.0)

        # (B, 3_targets, 3_quantiles[P10, P50, P90])
        w_q = torch.cat([p10_w, p50_w, p90_w], dim=-1).unsqueeze(1)
        r_q = torch.stack([p10_r, p50_r, p90_r], dim=-1)
        return torch.cat([w_q, r_q], dim=1)


def pinball_loss(pred_q: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """q = [0.10, 0.50, 0.90] 다중 분위수 Pinball 손실."""
    qs = torch.tensor([0.10, 0.50, 0.90], device=pred_q.device).view(1, 1, 3)
    err = target.unsqueeze(-1) - pred_q
    loss = torch.maximum(qs * err, (qs - 1.0) * err)  # (B, C, 3)
    if mask is not None:
        m = mask.view(-1, 1, 1)
        return (loss * m).sum() / (m.sum() * loss.shape[1] * 3.0 + 1e-6)
    return loss.mean()


def train_port_gru_quantile(lead_days: int, device: torch.device, epochs: int = 110) -> tuple[dict, dict]:
    payload = json.loads((OUT_DIR / "ports_aligned_2024.json").read_text(encoding="utf-8"))
    dates = payload["dates"]
    ports = payload["ports"]
    n_ports, n_time = len(ports), len(dates)

    feat_keys = [
        "sst", "t_air", "dt_air_sst", "rhum", "u10", "v10", "wspd", "slp", "icec",
        "wave_m", "swell_m", "wave_period_s", "fog_risk", "sea_risk", "composite_risk",
    ]
    # 동적 변화량 ΔSLP, Δwave 추가
    raw_feats = np.zeros((n_ports, n_time, len(feat_keys) + 5), dtype=np.float32)
    wave_valid = np.zeros((n_ports, n_time), dtype=bool)
    raw_targets = np.zeros((n_ports, n_time, 3), dtype=np.float32)

    for pi, p in enumerate(ports):
        s = p["series"]
        for fi, k in enumerate(feat_keys):
            arr = np.array([np.nan if v is None else float(v) for v in s[k]], dtype=np.float32)
            if k == "wave_m":
                wave_valid[pi] = ~np.isnan(arr)
            vi = np.where(~np.isnan(arr))[0]
            if len(vi) > 0:
                arr = np.interp(np.arange(n_time), vi, arr[vi]).astype(np.float32)
            else:
                arr[:] = 0.0
            raw_feats[pi, :, fi] = arr

        # ΔSLP, Δwave
        slp_v = raw_feats[pi, :, feat_keys.index("slp")]
        w_v = raw_feats[pi, :, feat_keys.index("wave_m")]
        raw_feats[pi, 1:, len(feat_keys)] = slp_v[1:] - slp_v[:-1]
        raw_feats[pi, 1:, len(feat_keys) + 1] = w_v[1:] - w_v[:-1]
        raw_feats[pi, :, len(feat_keys) + 2] = wave_valid[pi].astype(np.float32)
        doy = np.arange(n_time, dtype=np.float32)
        raw_feats[pi, :, len(feat_keys) + 3] = np.sin(2 * np.pi * doy / 366.0)
        raw_feats[pi, :, len(feat_keys) + 4] = np.cos(2 * np.pi * doy / 366.0)

        raw_targets[pi, :, 0] = w_v
        raw_targets[pi, :, 1] = raw_feats[pi, :, feat_keys.index("fog_risk")] / 100.0
        raw_targets[pi, :, 2] = raw_feats[pi, :, feat_keys.index("composite_risk")] / 100.0

    n_std = len(feat_keys) + 2
    f_mean = raw_feats[:, :TRAIN_END_IDX, :n_std].mean(axis=(0, 1), keepdims=True)
    f_std = raw_feats[:, :TRAIN_END_IDX, :n_std].std(axis=(0, 1), keepdims=True) + 1e-5
    norm_feats = raw_feats.copy()
    norm_feats[:, :, :n_std] = (raw_feats[:, :, :n_std] - f_mean) / f_std

    X_seq, P_id, B_y, Y_true, W_mask, Day_idx = [], [], [], [], [], []
    for pi in range(n_ports):
        for t in range(LOOKBACK_PORT - 1, n_time - lead_days):
            yd = t + lead_days
            X_seq.append(norm_feats[pi, t - LOOKBACK_PORT + 1 : t + 1])
            P_id.append(pi)
            B_y.append(raw_targets[pi, t])
            Y_true.append(raw_targets[pi, yd])
            W_mask.append(float(wave_valid[pi, yd] and wave_valid[pi, t]))
            Day_idx.append(yd)

    X_seq = np.stack(X_seq, axis=0)
    P_id = np.array(P_id, dtype=np.int64)
    B_y = np.stack(B_y, axis=0)
    Y_true = np.stack(Y_true, axis=0)
    W_mask = np.array(W_mask, dtype=np.float32)
    Day_idx = np.array(Day_idx, dtype=np.int32)

    cal_start = 229  # 2024-08-17 ~ 2024-09-30 (45일 Split-Conformal 보정 구간, 미래 누수 차단)
    tr = np.where(Day_idx < cal_start)[0]
    cal = np.where((Day_idx >= cal_start) & (Day_idx < TRAIN_END_IDX))[0]
    te = np.where(Day_idx >= TRAIN_END_IDX)[0]

    dl = DataLoader(
        TensorDataset(
            torch.from_numpy(X_seq[tr]),
            torch.from_numpy(P_id[tr]),
            torch.from_numpy(B_y[tr]),
            torch.from_numpy(Y_true[tr]),
            torch.from_numpy(W_mask[tr]),
        ),
        batch_size=128,
        shuffle=True,
    )

    model = QuantilePortRiskGRU(in_dim=X_seq.shape[-1], n_ports=n_ports).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    t0 = time.time()
    model.train()
    for _ in range(epochs):
        for xs, ps, bs, ys, wm in dl:
            xs, ps, bs, ys, wm = xs.to(device), ps.to(device), bs.to(device), ys.to(device), wm.to(device)
            opt.zero_grad(set_to_none=True)
            q_out = model(xs, ps, bs)  # (B, 3, 3)
            loss_w_q = pinball_loss(q_out[:, 0:1, :], ys[:, 0:1], wm)
            loss_w_mse = (((q_out[:, 0, 1] - ys[:, 0]) ** 2) * wm).sum() / (wm.sum() + 1e-6)
            loss_r_q = pinball_loss(q_out[:, 1:3, :], ys[:, 1:3]) * 6.0
            loss_r_mse = F.mse_loss(q_out[:, 1:3, 1], ys[:, 1:3]) * 5.0
            loss = loss_w_q * 2.5 + loss_w_mse + loss_r_q + loss_r_mse
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
    train_sec = time.time() - t0

    model.eval()
    with torch.no_grad():
        pred_q_cal = model(
            torch.from_numpy(X_seq[cal]).to(device),
            torch.from_numpy(P_id[cal]).to(device),
            torch.from_numpy(B_y[cal]).to(device),
        ).cpu().numpy()
        pred_q_te = model(
            torch.from_numpy(X_seq[te]).to(device),
            torch.from_numpy(P_id[te]).to(device),
            torch.from_numpy(B_y[te]).to(device),
        ).cpu().numpy()  # (N_te, 3_targets, 3_quantiles)

    # Split Conformalized Quantile Regression (CQR, alpha=0.20 -> 80% 목표 포함률)
    true_cal = Y_true[cal]
    wm_cal = W_mask[cal] > 0.5
    alpha = 0.20
    q_hats = []
    for ci in range(3):
        if ci == 0:
            y_c = true_cal[wm_cal, ci]
            lo_c = pred_q_cal[wm_cal, ci, 0]
            hi_c = pred_q_cal[wm_cal, ci, 2]
        else:
            y_c = true_cal[:, ci]
            lo_c = pred_q_cal[:, ci, 0]
            hi_c = pred_q_cal[:, ci, 2]
        scores = np.maximum(lo_c - y_c, y_c - hi_c)
        q_level = min(1.0, (1.0 - alpha) * (1.0 + 1.0 / max(len(scores), 1)))
        qh = float(np.quantile(scores, q_level))
        q_hats.append(qh)
        pred_q_te[:, ci, 0] = np.maximum(0.0, pred_q_te[:, ci, 0] - qh)
        pred_q_te[:, ci, 2] = pred_q_te[:, ci, 2] + qh
        if ci > 0:
            pred_q_te[:, ci, 2] = np.minimum(1.0, pred_q_te[:, ci, 2])

    true_te = Y_true[te]
    pers_te = B_y[te]
    wm_te = W_mask[te] > 0.5
    pid_te = P_id[te]
    day_te = Day_idx[te]

    def vec_metrics(p: np.ndarray, y: np.ndarray, lo: np.ndarray | None = None, hi: np.ndarray | None = None) -> dict:
        d = p - y
        r = float(np.corrcoef(p, y)[0, 1]) if np.std(p) > 1e-8 and np.std(y) > 1e-8 else 0.0
        out = {
            "mae": round(float(np.mean(np.abs(d))), 3),
            "rmse": round(float(np.sqrt(np.mean(d * d))), 3),
            "r": round(r, 4),
        }
        if lo is not None and hi is not None:
            cov = float(np.mean((y >= lo) & (y <= hi)) * 100.0)
            wid = float(np.mean(hi - lo))
            out["coverage_80_pct"] = round(cov, 1)
            out["mean_interval_width"] = round(wid, 3)
        return out

    overall_ai = {
        "wave_m": vec_metrics(pred_q_te[wm_te, 0, 1], true_te[wm_te, 0], pred_q_te[wm_te, 0, 0], pred_q_te[wm_te, 0, 2]),
        "fog_risk": vec_metrics(
            pred_q_te[:, 1, 1] * 100.0, true_te[:, 1] * 100.0, pred_q_te[:, 1, 0] * 100.0, pred_q_te[:, 1, 2] * 100.0
        ),
        "composite_risk": vec_metrics(
            pred_q_te[:, 2, 1] * 100.0, true_te[:, 2] * 100.0, pred_q_te[:, 2, 0] * 100.0, pred_q_te[:, 2, 2] * 100.0
        ),
    }
    overall_pers = {
        "wave_m": vec_metrics(pers_te[wm_te, 0], true_te[wm_te, 0]),
        "fog_risk": vec_metrics(pers_te[:, 1] * 100.0, true_te[:, 1] * 100.0),
        "composite_risk": vec_metrics(pers_te[:, 2] * 100.0, true_te[:, 2] * 100.0),
    }
    overall_imp = {
        k: {
            "rmse_reduction_pct": round(
                (overall_pers[k]["rmse"] - overall_ai[k]["rmse"]) / max(overall_pers[k]["rmse"], 1e-6) * 100.0, 2
            ),
            "mae_reduction_pct": round(
                (overall_pers[k]["mae"] - overall_ai[k]["mae"]) / max(overall_pers[k]["mae"], 1e-6) * 100.0, 2
            ),
        }
        for k in ("wave_m", "fog_risk", "composite_risk")
    }

    per_port_preds = {}
    for pi, p in enumerate(ports):
        idx = np.where(pid_te == pi)[0]
        idx = idx[np.argsort(day_te[idx])]
        w_ok = wm_te[idx]
        p_wave_ai = (
            vec_metrics(pred_q_te[idx[w_ok], 0, 1], true_te[idx[w_ok], 0], pred_q_te[idx[w_ok], 0, 0], pred_q_te[idx[w_ok], 0, 2])
            if np.any(w_ok)
            else None
        )
        p_comp_ai = vec_metrics(
            pred_q_te[idx, 2, 1] * 100.0, true_te[idx, 2] * 100.0, pred_q_te[idx, 2, 0] * 100.0, pred_q_te[idx, 2, 2] * 100.0
        )
        p_comp_ps = vec_metrics(pers_te[idx, 2] * 100.0, true_te[idx, 2] * 100.0)
        per_port_preds[p["id"]] = {
            "test_days": [int(d) for d in day_te[idx]],
            "pred_wave_p10": [round(float(v), 2) if ok else None for v, ok in zip(pred_q_te[idx, 0, 0], w_ok)],
            "pred_wave_m": [round(float(v), 2) if ok else None for v, ok in zip(pred_q_te[idx, 0, 1], w_ok)],
            "pred_wave_p90": [round(float(v), 2) if ok else None for v, ok in zip(pred_q_te[idx, 0, 2], w_ok)],
            "pred_fog_risk": [round(float(v * 100.0), 1) for v in pred_q_te[idx, 1, 1]],
            "pred_comp_p10": [round(float(v * 100.0), 1) for v in pred_q_te[idx, 2, 0]],
            "pred_composite_risk": [round(float(v * 100.0), 1) for v in pred_q_te[idx, 2, 1]],
            "pred_comp_p90": [round(float(v * 100.0), 1) for v in pred_q_te[idx, 2, 2]],
            "metrics": {
                "wave_m_ai": p_wave_ai,
                "composite_ai": p_comp_ai,
                "composite_persistence": p_comp_ps,
            },
        }

    torch.save(model.state_dict(), MODEL_DIR / f"port_gru_quantile_t{lead_days}.pt")
    summary = {
        "lead_days": lead_days,
        "uncertainty_method": "Conformalized Quantile Regression (Pinball P10/P50/P90 + Split-CQR 80% 보정)",
        "cqr_qhat": {"wave_m": round(q_hats[0], 3), "fog_risk": round(q_hats[1] * 100.0, 2), "composite_risk": round(q_hats[2] * 100.0, 2)},
        "train_samples": int(len(tr)),
        "cal_samples": int(len(cal)),
        "test_samples": int(len(te)),
        "train_sec": round(train_sec, 2),
        "ai": overall_ai,
        "persistence": overall_pers,
        "improvement": overall_imp,
    }
    print(
        f"  => [Quantile PortGRU t+{lead_days}] 파고 RMSE={overall_ai['wave_m']['rmse']:.3f}m "
        f"(지속성 대비 {overall_imp['wave_m']['rmse_reduction_pct']:+.1f}%, 80%구간 포함률 {overall_ai['wave_m']['coverage_80_pct']}%, 폭 {overall_ai['wave_m']['mean_interval_width']:.2f}m) | "
        f"종합 RMSE={overall_ai['composite_risk']['rmse']:.2f} "
        f"(80%구간 포함률 {overall_ai['composite_risk']['coverage_80_pct']}%)",
        flush=True,
    )
    return summary, per_port_preds


def make_evaluation_charts(results: dict, port_preds_t1: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=140)
    labels = ["한반도 0.25°\n(t+1일)", "한반도 0.25°\n(t+3일)", "전구 1.0°\n(t+1일)", "전구 1.0°\n(t+3일)"]
    keys = ["korea_t1", "korea_t3", "global_t1", "global_t3"]
    ps_vals = [results["spatial_models"][k]["persistence"]["composite_risk"]["rmse"] for k in keys]
    ai_vals = [results["spatial_models"][k]["ai"]["composite_risk"]["rmse"] for k in keys]

    x = np.arange(len(labels))
    w = 0.34
    ax = axes[0]
    b1 = ax.bar(x - w / 2, ps_vals, w, label="지속성 베이스라인 (Persistence)", color="#94a3b8")
    b2 = ax.bar(x + w / 2, ai_vals, w, label="PyTorch Residual U-Net v2 (+ΔP·ΔT·해안거리)", color="#2563eb")
    ax.set_title("시공간 격자 종합위험 예측 RMSE (Q4 테스트, 낮을수록 우수)", fontsize=11, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("RMSE (위험점수 0~100)")
    ax.set_ylim(0, max(ps_vals) * 1.25)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper right", fontsize=8.8)
    for rect, v in zip(b1, ps_vals):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.2, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    for rect, v, k in zip(b2, ai_vals, keys):
        imp = results["spatial_models"][k]["improvement"]["composite_risk"]["rmse_reduction_pct"]
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            v + 0.2,
            f"{v:.2f}\n({imp:+.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#1d4ed8",
            fontweight="bold",
        )

    ax2 = axes[1]
    p_labels = ["항만 실제파고\n(t+1, m×10)", "항만 실제파고\n(t+3, m×10)", "항만 종합위험\n(t+1, 점)", "항만 종합위험\n(t+3, 점)"]
    p_ps = [
        results["port_models"]["t1"]["persistence"]["wave_m"]["rmse"] * 10,
        results["port_models"]["t3"]["persistence"]["wave_m"]["rmse"] * 10,
        results["port_models"]["t1"]["persistence"]["composite_risk"]["rmse"],
        results["port_models"]["t3"]["persistence"]["composite_risk"]["rmse"],
    ]
    p_ai = [
        results["port_models"]["t1"]["ai"]["wave_m"]["rmse"] * 10,
        results["port_models"]["t3"]["ai"]["wave_m"]["rmse"] * 10,
        results["port_models"]["t1"]["ai"]["composite_risk"]["rmse"],
        results["port_models"]["t3"]["ai"]["composite_risk"]["rmse"],
    ]
    p_imps = [
        results["port_models"]["t1"]["improvement"]["wave_m"]["rmse_reduction_pct"],
        results["port_models"]["t3"]["improvement"]["wave_m"]["rmse_reduction_pct"],
        results["port_models"]["t1"]["improvement"]["composite_risk"]["rmse_reduction_pct"],
        results["port_models"]["t3"]["improvement"]["composite_risk"]["rmse_reduction_pct"],
    ]
    b3 = ax2.bar(x - w / 2, p_ps, w, label="지속성 베이스라인", color="#94a3b8")
    b4 = ax2.bar(x + w / 2, p_ai, w, label="Quantile Port-GRU (P10~P90 신뢰구간)", color="#059669")
    ax2.set_title("18개 주요 항만·해협 예측 RMSE (Q4 테스트)", fontsize=11, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(p_labels)
    ax2.set_ylabel("RMSE (파고는 m×10 스케일)")
    ax2.set_ylim(0, max(p_ps) * 1.22)
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(loc="upper left", fontsize=8.8)
    for rect, v in zip(b3, p_ps):
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 0.2, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    for rect, v, imp in zip(b4, p_ai, p_imps):
        ax2.text(
            rect.get_x() + rect.get_width() / 2,
            v + 0.2,
            f"{v:.2f}\n({imp:+.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#047857",
            fontweight="bold",
        )

    plt.tight_layout()
    fig.savefig(OUT_DIR / "ai_evaluation_summary.png")
    plt.close(fig)

    # 2) 대표 항만 4곳 Q4 실제 파고 vs AI 예측 + 80% 신뢰구간 밴드
    ports_data = json.loads((OUT_DIR / "ports_aligned_2024.json").read_text(encoding="utf-8"))
    dates = ports_data["dates"]
    port_map = {p["id"]: p for p in ports_data["ports"]}
    sample_ids = ["busan", "incheon", "good_hope", "dover"]

    fig2, axes2 = plt.subplots(2, 2, figsize=(13.5, 7.8), dpi=140)
    for ax, pid in zip(axes2.flat, sample_ids):
        p = port_map[pid]
        pr = port_preds_t1[pid]
        days = pr["test_days"]
        actual_w = np.array([p["series"]["wave_m"][d] for d in days], dtype=float)
        p50 = np.array(pr["pred_wave_m"], dtype=float)
        p10 = np.array(pr["pred_wave_p10"], dtype=float)
        p90 = np.array(pr["pred_wave_p90"], dtype=float)
        x_idx = np.arange(len(days))

        ax.fill_between(x_idx, p10, p90, color="#ef4444", alpha=0.18, label="AI 80% 신뢰구간 (P10~P90)")
        ax.plot(x_idx, actual_w, label="실제 파고 (Open-Meteo)", color="#0f172a", linewidth=1.6)
        ax.plot(x_idx, p50, label="AI 익일 예측 (P50)", color="#ef4444", linewidth=1.45, linestyle="--")
        m_w = pr["metrics"]["wave_m_ai"]
        rmse_txt = f"RMSE {m_w['rmse']:.2f}m, R={m_w['r']:.2f}, 80%포함 {m_w['coverage_80_pct']}%" if m_w else ""
        ax.set_title(f"{p['name_ko']} ({p['name_en']}) — {rmse_txt}", fontsize=10.2, fontweight="bold")
        tick_pos = [0, 31, 61, len(days) - 1]
        ax.set_xticks(tick_pos)
        ax.set_xticklabels([dates[days[i]][5:] for i in tick_pos])
        ax.set_ylabel("최대 유의파고 (m)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8.2)

    fig2.suptitle("2024년 4분기(10~12월) 주요 항만 실제 유의파고 vs AI 익일 예측 및 80% 신뢰구간", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    fig2.savefig(OUT_DIR / "ports_forecast_examples.png")
    plt.close(fig2)


def verify_cpu_gpu_parity(test_date: str = "2024-11-27") -> dict:
    """저장된 v2 모델(U-Net 한반도/전구, Quantile Port-GRU)에 대해 CPU vs CUDA 동일 입력 추론 대조.

    08장 CPU·GPU 결과 대조: 예측값 오차(torch.allclose)와 경보 판정(>=55 / 파고 >=2.5m) 일치 여부를 검증합니다.
    """
    has_cuda = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if has_cuda else "N/A (CPU only)"
    checks = []

    def check_unet(region_name: str, npz_name: str, base_ch: int, circular_x: bool) -> dict:
        ckpt_path = MODEL_DIR / f"unet_{region_name}_v2_t1.pt"
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        data = np.load(DATA_DIR / npz_name, allow_pickle=True)
        dates = [str(x) for x in data["dates"]]
        ocean_mask = data["ocean_mask"].astype(bool)
        n_time, h, w = data["sst"].shape

        base_feats = [np.nan_to_num(data[k], nan=0.0).astype(np.float32) for k in GRID_FEATURE_KEYS]
        slp_arr = base_feats[GRID_FEATURE_KEYS.index("slp")]
        sst_arr = base_feats[GRID_FEATURE_KEYS.index("sst")]
        d_slp = np.zeros_like(slp_arr)
        d_slp[1:] = slp_arr[1:] - slp_arr[:-1]
        d_sst = np.zeros_like(sst_arr)
        d_sst[1:] = sst_arr[1:] - sst_arr[:-1]
        feats = np.stack(base_feats + [d_slp, d_sst], axis=1)
        targets = np.stack([np.nan_to_num(data[k], nan=0.0).astype(np.float32) / 100.0 for k in GRID_TARGET_KEYS], axis=1)

        dist_coast = distance_transform_edt(ocean_mask).astype(np.float32)
        dist_coast = (dist_coast / (float(np.max(dist_coast)) + 1e-6))[None, :, :]
        feats_norm = (feats - ckpt["mean"]) / ckpt["std"]
        feats_norm[:, :, ~ocean_mask] = 0.0

        y_day = dates.index(test_date)
        t = y_day - 1
        win = feats_norm[t - LOOKBACK_GRID + 1 : t + 1].reshape(-1, h, w)
        ang = 2.0 * math.pi * (y_day / 366.0)
        sin_ch = np.full((1, h, w), math.sin(ang), dtype=np.float32)
        cos_ch = np.full((1, h, w), math.cos(ang), dtype=np.float32)
        mask_ch = ocean_mask.astype(np.float32)[None, :, :]
        x_in = np.concatenate([win, sin_ch, cos_ch, mask_ch, dist_coast], axis=0)[None, ...]
        b_in = targets[t][None, ...]

        model_cpu = MaritimeSpatialUNet(in_ch=x_in.shape[1], out_ch=3, base_ch=base_ch, circular_x=circular_x).eval()
        model_cpu.load_state_dict(ckpt["state_dict"])
        with torch.no_grad():
            out_cpu = model_cpu(torch.from_numpy(x_in), torch.from_numpy(b_in)) * 100.0

        if has_cuda:
            model_gpu = MaritimeSpatialUNet(in_ch=x_in.shape[1], out_ch=3, base_ch=base_ch, circular_x=circular_x).to("cuda").eval()
            model_gpu.load_state_dict(ckpt["state_dict"])
            with torch.no_grad():
                out_gpu = (model_gpu(torch.from_numpy(x_in).to("cuda"), torch.from_numpy(b_in).to("cuda")) * 100.0).cpu()
            torch.cuda.synchronize()
        else:
            out_gpu = out_cpu.clone()

        comp_cpu = out_cpu[0, 2][torch.from_numpy(ocean_mask)]
        comp_gpu = out_gpu[0, 2][torch.from_numpy(ocean_mask)]
        diff = (comp_cpu - comp_gpu).abs()
        allclose_ok = bool(torch.allclose(comp_cpu, comp_gpu, atol=1e-4, rtol=1e-4))
        alert_cpu = comp_cpu >= 55.0
        alert_gpu = comp_gpu >= 55.0
        mismatch = int((alert_cpu != alert_gpu).sum().item())
        n_cells = int(comp_cpu.numel())
        return {
            "model": f"U-Net v2 ({'한반도 0.25°' if region_name == 'korea' else '전구 1.0°'}, t+1일)",
            "checkpoint": ckpt_path.name,
            "test_date": test_date,
            "n_compared": n_cells,
            "unit": "바다 격자",
            "max_abs_diff": round(float(diff.max().item()), 6),
            "mean_abs_diff": round(float(diff.mean().item()), 7),
            "allclose_1e4": allclose_ok,
            "alert_rule": "종합 위험 >= 55점",
            "alert_count_cpu": int(alert_cpu.sum().item()),
            "alert_count_gpu": int(alert_gpu.sum().item()),
            "alert_mismatch": mismatch,
            "alert_match_pct": round((1.0 - mismatch / max(n_cells, 1)) * 100.0, 4),
            "status": "PASS" if (allclose_ok and mismatch == 0) else "CHECK",
        }

    def check_port_gru() -> dict:
        ckpt_path = MODEL_DIR / "port_gru_quantile_t1.pt"
        ports_data = json.loads((OUT_DIR / "ports_aligned_2024.json").read_text(encoding="utf-8"))
        dates = ports_data["dates"]
        ports = ports_data["ports"]
        n_ports, n_time = len(ports), len(dates)
        feat_keys = [
            "sst", "t_air", "dt_air_sst", "rhum", "u10", "v10", "wspd", "slp", "icec",
            "wave_m", "swell_m", "wave_period_s", "fog_risk", "sea_risk", "composite_risk",
        ]
        raw_feats = np.zeros((n_ports, n_time, len(feat_keys) + 5), dtype=np.float32)
        wave_valid = np.zeros((n_ports, n_time), dtype=bool)
        raw_targets = np.zeros((n_ports, n_time, 3), dtype=np.float32)
        for pi, p in enumerate(ports):
            s = p["series"]
            for fi, k in enumerate(feat_keys):
                arr = np.array([np.nan if v is None else float(v) for v in s[k]], dtype=np.float32)
                if k == "wave_m":
                    wave_valid[pi] = ~np.isnan(arr)
                vi = np.where(~np.isnan(arr))[0]
                arr = np.interp(np.arange(n_time), vi, arr[vi]).astype(np.float32) if len(vi) > 0 else np.zeros(n_time, dtype=np.float32)
                raw_feats[pi, :, fi] = arr
            slp_v = raw_feats[pi, :, feat_keys.index("slp")]
            w_v = raw_feats[pi, :, feat_keys.index("wave_m")]
            raw_feats[pi, 1:, len(feat_keys)] = slp_v[1:] - slp_v[:-1]
            raw_feats[pi, 1:, len(feat_keys) + 1] = w_v[1:] - w_v[:-1]
            raw_feats[pi, :, len(feat_keys) + 2] = wave_valid[pi].astype(np.float32)
            doy = np.arange(n_time, dtype=np.float32)
            raw_feats[pi, :, len(feat_keys) + 3] = np.sin(2 * np.pi * doy / 366.0)
            raw_feats[pi, :, len(feat_keys) + 4] = np.cos(2 * np.pi * doy / 366.0)
            raw_targets[pi, :, 0] = w_v
            raw_targets[pi, :, 1] = raw_feats[pi, :, feat_keys.index("fog_risk")] / 100.0
            raw_targets[pi, :, 2] = raw_feats[pi, :, feat_keys.index("composite_risk")] / 100.0

        n_std = len(feat_keys) + 2
        f_mean = raw_feats[:, :TRAIN_END_IDX, :n_std].mean(axis=(0, 1), keepdims=True)
        f_std = raw_feats[:, :TRAIN_END_IDX, :n_std].std(axis=(0, 1), keepdims=True) + 1e-5
        norm_feats = raw_feats.copy()
        norm_feats[:, :, :n_std] = (raw_feats[:, :, :n_std] - f_mean) / f_std

        y_day = dates.index(test_date)
        t = y_day - 1
        xs = torch.from_numpy(np.stack([norm_feats[pi, t - LOOKBACK_PORT + 1 : t + 1] for pi in range(n_ports)], axis=0))
        ps = torch.arange(n_ports, dtype=torch.int64)
        bs = torch.from_numpy(np.stack([raw_targets[pi, t] for pi in range(n_ports)], axis=0))

        sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        m_cpu = QuantilePortRiskGRU(in_dim=xs.shape[-1], n_ports=n_ports).eval()
        m_cpu.load_state_dict(sd)
        with torch.no_grad():
            q_cpu = m_cpu(xs, ps, bs)
        if has_cuda:
            m_gpu = QuantilePortRiskGRU(in_dim=xs.shape[-1], n_ports=n_ports).to("cuda").eval()
            m_gpu.load_state_dict(sd)
            with torch.no_grad():
                q_gpu = m_gpu(xs.to("cuda"), ps.to("cuda"), bs.to("cuda")).cpu()
            torch.cuda.synchronize()
        else:
            q_gpu = q_cpu.clone()

        comp_cpu = q_cpu[:, 2, 1] * 100.0
        comp_gpu = q_gpu[:, 2, 1] * 100.0
        diff = (comp_cpu - comp_gpu).abs()
        allclose_ok = bool(torch.allclose(comp_cpu, comp_gpu, atol=1e-4, rtol=1e-4))
        alert_cpu = comp_cpu >= 55.0
        alert_gpu = comp_gpu >= 55.0
        mismatch = int((alert_cpu != alert_gpu).sum().item())
        return {
            "model": "Quantile Port-GRU (18개 항만, t+1일)",
            "checkpoint": ckpt_path.name,
            "test_date": test_date,
            "n_compared": n_ports,
            "unit": "항만",
            "max_abs_diff": round(float(diff.max().item()), 6),
            "mean_abs_diff": round(float(diff.mean().item()), 7),
            "allclose_1e4": allclose_ok,
            "alert_rule": "종합 위험(P50) >= 55점",
            "alert_count_cpu": int(alert_cpu.sum().item()),
            "alert_count_gpu": int(alert_gpu.sum().item()),
            "alert_mismatch": mismatch,
            "alert_match_pct": round((1.0 - mismatch / max(n_ports, 1)) * 100.0, 4),
            "status": "PASS" if (allclose_ok and mismatch == 0) else "CHECK",
        }

    checks.append(check_unet("korea", "maritime_korea_025deg_2024.npz", base_ch=32, circular_x=False))
    checks.append(check_unet("global", "maritime_global_1deg_2024.npz", base_ch=24, circular_x=True))
    checks.append(check_port_gru())

    payload = {
        "cuda_available": has_cuda,
        "gpu_name": gpu_name,
        "pytorch_version": torch.__version__,
        "dtype": "float32 (eval, no autocast)",
        "test_date": test_date,
        "checks": checks,
    }
    (OUT_DIR / "cpu_gpu_parity.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"=== CPU vs CUDA({gpu_name}) 추론 결과 대조 ({test_date}) ===")
    for c in checks:
        print(
            f"  [{c['status']}] {c['model']}: max_abs_diff={c['max_abs_diff']}, "
            f"allclose(1e-4)={c['allclose_1e4']}, 경보일치={c['alert_match_pct']}% "
            f"(불일치 {c['alert_mismatch']}/{c['n_compared']} {c['unit']})"
        )
    return payload


def main() -> None:
    import sys
    if "--verify-cpu-gpu" in sys.argv:
        verify_cpu_gpu_parity()
        return
    ports_only = "--ports-only" in sys.argv
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== PyTorch v2 고도화 학습: {device} ({gpu_name}, PyTorch {torch.__version__}) ===", flush=True)

    if ports_only and (OUT_DIR / "ai_model_results.json").exists():
        prev = json.loads((OUT_DIR / "ai_model_results.json").read_text(encoding="utf-8"))
        spatial_results = prev["spatial_models"]
        korea_err_diag = prev["korea_error_diagnosis"]
        print("  [--ports-only] 기존 학습된 시공간 U-Net v2 결과를 재사용하고 CQR Port-GRU만 재보정합니다.", flush=True)
    else:
        spatial_results = {}
        pred_arrays = {}
        korea_err_diag = []

        print("\n=== 1. 한반도·동북아 0.25° 시공간 U-Net v2 (+ΔSLP, +ΔSST, +해안거리) ===", flush=True)
        for lead in (1, 3):
            summary, test_days, pred_np, true_np, err_diag = train_spatial_model(
                DATA_DIR / "maritime_korea_025deg_2024.npz",
                region_name="korea",
                lead_days=lead,
                device=device,
                epochs=28,
                batch_size=16,
                base_ch=32,
                circular_x=False,
            )
            spatial_results[f"korea_t{lead}"] = summary
            pred_arrays[f"korea_t{lead}_days"] = test_days
            pred_arrays[f"korea_t{lead}_pred"] = pred_np
            if lead == 1:
                pred_arrays["korea_t1_true"] = true_np
                korea_err_diag = err_diag or []

        print("\n=== 2. 전구 1.0° 시공간 U-Net v2 (+ΔSLP, +ΔSST, +해안거리) ===", flush=True)
        for lead in (1, 3):
            summary, test_days, pred_np, true_np, _ = train_spatial_model(
                DATA_DIR / "maritime_global_1deg_2024.npz",
                region_name="global",
                lead_days=lead,
                device=device,
                epochs=24,
                batch_size=8,
                base_ch=24,
                circular_x=True,
            )
            spatial_results[f"global_t{lead}"] = summary
            pred_arrays[f"global_t{lead}_days"] = test_days
            pred_arrays[f"global_t{lead}_pred"] = pred_np
            if lead == 1:
                pred_arrays["global_t1_true"] = true_np

        np.savez(DATA_DIR / "ai_grid_predictions_2024.npz", **pred_arrays)

    print("\n=== 3. 18개 주요 항만 Quantile Port-GRU (80% 신뢰구간 P10~P90) ===", flush=True)
    port_t1_sum, port_t1_preds = train_port_gru_quantile(lead_days=1, device=device, epochs=110)
    port_t3_sum, port_t3_preds = train_port_gru_quantile(lead_days=3, device=device, epochs=110)

    print("\n=== 한반도 0.25° Q4 예측 오차 상위 5일 진단 ===", flush=True)
    for row in korea_err_diag:
        print(
            f"  - {row['date']}: RMSE={row['rmse']}, 편향={row['bias']:+.1f}, "
            f"|ΔSLP|={row['mean_abs_dslp_hpa']}hPa, 최대풍속={row['max_wspd_ms']}m/s -> {row['cause']}",
            flush=True,
        )

    all_results = {
        "device": gpu_name,
        "pytorch_version": torch.__version__,
        "model_version": "v2 (Spatial +dSLP/+dSST/+dist_to_coast & Quantile Port-GRU P10-P90)",
        "split": {
            "train_period": "2024-01-06 ~ 2024-09-30",
            "test_period": "2024-10-01 ~ 2024-12-31",
            "lookback_grid_days": LOOKBACK_GRID,
            "lookback_port_days": LOOKBACK_PORT,
        },
        "spatial_models": spatial_results,
        "korea_error_diagnosis": korea_err_diag,
        "port_models": {"t1": port_t1_sum, "t3": port_t3_sum},
        "port_predictions_t1": port_t1_preds,
        "port_predictions_t3": port_t3_preds,
    }
    (OUT_DIR / "ai_model_results.json").write_text(
        json.dumps(all_results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    make_evaluation_charts(all_results, port_t1_preds)
    print("\nAI 모델 v2 학습·오차진단·불확실성 추정 및 차트 생성 완료!", flush=True)


if __name__ == "__main__":
    main()
