"""Train Branch A: SegFormer-B2 on SUIM with Weighted CE + Soft Dice Loss."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import SegformerForSemanticSegmentation

from src.suim_dataset import (
    CLASS_CODES,
    NUM_CLASSES,
    SUIMDataset,
    compute_class_distribution,
    compute_class_weights,
    get_train_val_test_splits,
)


class CombinedSegLoss(nn.Module):
    """Class-weighted Cross Entropy + Multi-class Soft Dice Loss."""

    def __init__(self, class_weights: torch.Tensor, ce_weight: float = 0.6, dice_weight: float = 0.4) -> None:
        super().__init__()
        self.register_buffer("class_weights", class_weights)
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, weight=self.class_weights)

        probs = F.softmax(logits, dim=1)
        one_hot = F.one_hot(targets, num_classes=logits.shape[1]).permute(0, 3, 1, 2).float()
        dims = (0, 2, 3)
        intersection = torch.sum(probs * one_hot, dims)
        cardinality = torch.sum(probs + one_hot, dims)
        valid = torch.sum(one_hot, dims) > 0
        dice_per_class = (2.0 * intersection + 1e-5) / (cardinality + 1e-5)
        dice_loss = 1.0 - dice_per_class[valid].mean() if valid.any() else 1.0 - dice_per_class.mean()

        return self.ce_weight * ce + self.dice_weight * dice_loss


def update_confusion_matrix(conf: np.ndarray, preds: np.ndarray, targets: np.ndarray, num_classes: int = NUM_CLASSES) -> None:
    mask = (targets >= 0) & (targets < num_classes)
    hist = np.bincount(
        num_classes * targets[mask].astype(np.int64) + preds[mask].astype(np.int64),
        minlength=num_classes * num_classes,
    ).reshape(num_classes, num_classes)
    conf += hist


def compute_iou_from_confusion(conf: np.ndarray) -> Tuple[Dict[str, float], float, float]:
    tp = np.diag(conf).astype(np.float64)
    fp = conf.sum(axis=0).astype(np.float64) - tp
    fn = conf.sum(axis=1).astype(np.float64) - tp
    denom = tp + fp + fn
    ious = np.where(denom > 0, tp / np.maximum(denom, 1e-9), np.nan)
    per_class = {CLASS_CODES[i]: round(float(ious[i]), 4) for i in range(len(CLASS_CODES))}
    miou = float(np.nanmean(ious))
    pixel_acc = float(tp.sum() / max(1.0, conf.sum()))
    return per_class, miou, pixel_acc


def build_segformer(model_name: str = "nvidia/segformer-b2-finetuned-ade-512-512") -> SegformerForSemanticSegmentation:
    id2label = {i: code for i, code in enumerate(CLASS_CODES)}
    label2id = {code: i for i, code in enumerate(CLASS_CODES)}
    return SegformerForSemanticSegmentation.from_pretrained(
        model_name,
        num_labels=NUM_CLASSES,
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
        use_kernels=False,
    )


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool = True,
) -> Dict[str, object]:
    model.eval()
    total_loss = 0.0
    n_batches = 0
    conf = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)

    for batch in loader:
        pixel_values = batch["pixel_values"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
            outputs = model(pixel_values=pixel_values)
            logits = F.interpolate(
                outputs.logits,
                size=labels.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            loss = criterion(logits, labels)
        total_loss += float(loss.item())
        n_batches += 1
        preds = logits.argmax(dim=1).cpu().numpy()
        update_confusion_matrix(conf, preds, labels.cpu().numpy())

    per_class, miou, pixel_acc = compute_iou_from_confusion(conf)
    return {
        "loss": round(total_loss / max(1, n_batches), 5),
        "miou": round(miou, 4),
        "pixel_acc": round(pixel_acc, 4),
        "per_class_iou": per_class,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SegFormer-B2 on SUIM")
    parser.add_argument("--data-dir", type=Path, default=Path("data/suim_avoidance"))
    parser.add_argument("--model-name", type=str, default="nvidia/segformer-b2-finetuned-ade-512-512")
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--lr-backbone", type=float, default=6e-5)
    parser.add_argument("--lr-head", type=float, default=3e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--output-ckpt", type=Path, default=Path("checkpoints/segformer_b2_best.pt"))
    parser.add_argument("--history-out", type=Path, default=Path("outputs/train_history.json"))
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_pairs, val_pairs, test_pairs = get_train_val_test_splits(
        args.data_dir,
        val_ratio=0.12,
        seed=args.seed,
        split_cache=Path("outputs/splits.json"),
    )
    print(f"[DATA] train={len(train_pairs)}, val={len(val_pairs)}, test={len(test_pairs)}", flush=True)

    counts = compute_class_distribution(train_pairs)
    class_weights = compute_class_weights(counts)
    print(
        "[WEIGHTS]",
        {CLASS_CODES[i]: round(float(class_weights[i]), 3) for i in range(NUM_CLASSES)},
        flush=True,
    )

    train_ds = SUIMDataset(train_pairs, image_size=args.image_size, augment=True)
    val_ds = SUIMDataset(val_pairs, image_size=args.image_size, augment=False)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    model = build_segformer(args.model_name).to(device)
    criterion = CombinedSegLoss(class_weights=class_weights.to(device), ce_weight=0.6, dice_weight=0.4)

    backbone_params, head_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "decode_head" in name:
            head_params.append(param)
        else:
            backbone_params.append(param)

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.lr_backbone},
            {"params": head_params, "lr": args.lr_head},
        ],
        weight_decay=0.01,
    )
    total_epochs = 2 if args.smoke_test else args.epochs
    warmup_epochs = 1 if args.smoke_test else 2

    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(max(1, warmup_epochs))
        progress = (epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
        return max(0.05, 0.5 * (1.0 + np.cos(np.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    args.output_ckpt.parent.mkdir(parents=True, exist_ok=True)
    args.history_out.parent.mkdir(parents=True, exist_ok=True)

    best_miou = -1.0
    no_improve = 0
    history = []
    t_start = time.time()

    for epoch in range(1, total_epochs + 1):
        ep_start = time.time()
        model.train()
        running_loss = 0.0
        n_steps = 0

        for batch in train_loader:
            pixel_values = batch["pixel_values"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                outputs = model(pixel_values=pixel_values)
                logits = F.interpolate(
                    outputs.logits,
                    size=labels.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item())
            n_steps += 1

        scheduler.step()
        train_loss = running_loss / max(1, n_steps)
        val_metrics = evaluate_loader(model, val_loader, criterion, device, use_amp=True)
        elapsed = time.time() - ep_start
        mem_gb = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0

        rec = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "val_loss": val_metrics["loss"],
            "val_miou": val_metrics["miou"],
            "val_pixel_acc": val_metrics["pixel_acc"],
            "per_class_iou": val_metrics["per_class_iou"],
            "epoch_sec": round(elapsed, 2),
            "peak_vram_gb": round(mem_gb, 2),
        }
        history.append(rec)
        print(
            f"[Epoch {epoch:02d}/{total_epochs:02d}] "
            f"train_loss={train_loss:.4f} val_loss={val_metrics['loss']:.4f} "
            f"val_mIoU={val_metrics['miou']:.4f} acc={val_metrics['pixel_acc']:.4f} "
            f"vram={mem_gb:.2f}GB ({elapsed:.1f}s)",
            flush=True,
        )

        if float(val_metrics["miou"]) > best_miou:
            best_miou = float(val_metrics["miou"])
            no_improve = 0
            ckpt_path = Path("checkpoints/smoke_test.pt") if args.smoke_test else args.output_ckpt
            torch.save(
                {
                    "model_name": args.model_name,
                    "image_size": args.image_size,
                    "epoch": epoch,
                    "best_val_miou": best_miou,
                    "val_per_class_iou": val_metrics["per_class_iou"],
                    "class_weights": class_weights.tolist(),
                    "state_dict": model.state_dict(),
                },
                ckpt_path,
            )
            print(f"  -> Saved checkpoint to {ckpt_path} (val_mIoU={best_miou:.4f})", flush=True)
        else:
            no_improve += 1
            if not args.smoke_test and no_improve >= args.patience:
                print(f"[EARLY STOP] No val mIoU improvement for {args.patience} epochs.", flush=True)
                break

    summary = {
        "mode": "smoke_test" if args.smoke_test else "full_train",
        "model_name": args.model_name,
        "image_size": args.image_size,
        "best_val_miou": round(best_miou, 4),
        "total_time_sec": round(time.time() - t_start, 2),
        "history": history,
    }
    hist_path = Path("outputs/smoke_history.json") if args.smoke_test else args.history_out
    hist_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[DONE] mode={summary['mode']} best_val_mIoU={best_miou:.4f} time={summary['total_time_sec']}s", flush=True)


if __name__ == "__main__":
    main()
