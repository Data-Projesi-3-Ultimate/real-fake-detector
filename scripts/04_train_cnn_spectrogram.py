"""
Adım 4 — Yöntem 2 (2D Spektrogram CNN): Log-Mel Spektrogram + ResNet-18 (5-Fold CV).

spek.py'deki spektrogram yaklaşımını 16 GB GPU üzerinde fp16 hızlandırma ile
5-Fold Speaker-Disjoint Çapraz Doğrulama olarak eğitir.

Kullanım:
  python scripts/04_train_cnn_spectrogram.py
  python scripts/04_train_cnn_spectrogram.py --folds 0 1   # Sadece belirli fold'ları çalıştır/devam et
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset import AudioDeepfakeDataset
from src.metrics import evaluate_predictions
from src.models import SpectrogramResNet18
from src.utils import aggregate_fold_metrics, get_device, load_config, save_json, set_seed


def make_grad_scaler(use_fp16: bool, device: torch.device):
    enabled = use_fp16 and (device.type == "cuda")
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def autocast_ctx(use_fp16: bool, device: torch.device):
    enabled = use_fp16 and (device.type == "cuda")
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast("cuda", enabled=enabled)
    return torch.cuda.amp.autocast(enabled=enabled)


@torch.no_grad()
def evaluate_loader(model: nn.Module, loader: DataLoader, device: torch.device, use_fp16: bool) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_logits, all_labels = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with autocast_ctx(use_fp16, device):
            logits = model(x)
        all_logits.append(logits.float().cpu().numpy())
        all_labels.append(y.numpy())
    return np.concatenate(all_labels), np.concatenate(all_logits)


def train_one_fold(
    fold_idx: int,
    df: pd.DataFrame,
    cfg: Dict,
    device: torch.device,
    ckpt_path: Path,
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    aud = cfg["audio"]
    m_cfg = cfg["cnn_resnet"]
    hw = cfg["hardware"]
    use_fp16 = bool(hw["use_fp16"]) and device.type == "cuda"

    tr_df = df[df["fold"] != fold_idx].reset_index(drop=True)
    va_df = df[df["fold"] == fold_idx].reset_index(drop=True)

    tr_ds = AudioDeepfakeDataset(
        tr_df,
        mode="mel",
        sample_rate=int(aud["sample_rate"]),
        duration_sec=float(aud["duration_sec"]),
        rms_target_db=float(aud["rms_target_db"]),
        trim_silence=bool(aud["trim_silence"]),
        trim_top_db=float(aud["trim_top_db"]),
        is_train=True,
        augment_codec=False,
        n_mels=int(aud["n_mels"]),
        n_fft=int(aud["n_fft"]),
        hop_length=int(aud["hop_length"]),
        seed=int(cfg["seed"]) + fold_idx,
    )
    va_ds = AudioDeepfakeDataset(
        va_df,
        mode="mel",
        sample_rate=int(aud["sample_rate"]),
        duration_sec=float(aud["duration_sec"]),
        rms_target_db=float(aud["rms_target_db"]),
        trim_silence=bool(aud["trim_silence"]),
        trim_top_db=float(aud["trim_top_db"]),
        is_train=False,
        augment_codec=False,
        n_mels=int(aud["n_mels"]),
        n_fft=int(aud["n_fft"]),
        hop_length=int(aud["hop_length"]),
        seed=int(cfg["seed"]) + fold_idx,
    )

    tr_loader = DataLoader(
        tr_ds,
        batch_size=int(m_cfg["batch_size"]),
        shuffle=True,
        num_workers=int(hw["num_workers"]),
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    va_loader = DataLoader(
        va_ds,
        batch_size=int(m_cfg["batch_size"]),
        shuffle=False,
        num_workers=int(hw["num_workers"]),
        pin_memory=(device.type == "cuda"),
    )

    model = SpectrogramResNet18(pretrained=bool(m_cfg["pretrained"])).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(m_cfg["learning_rate"]),
        weight_decay=float(m_cfg["weight_decay"]),
    )
    epochs = int(m_cfg["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = make_grad_scaler(use_fp16, device)

    best_eer = 999.0
    best_logits = None
    best_labels = None
    best_metrics = None
    no_improve = 0
    patience = int(m_cfg["patience"])

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        pbar = tqdm(tr_loader, desc=f"ResNet18 Fold {fold_idx} | Ep {epoch}/{epochs}", leave=False)
        for x, y in pbar:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast_ctx(use_fp16, device):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item())
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()
        y_val, val_logits = evaluate_loader(model, va_loader, device, use_fp16)
        m = evaluate_predictions(y_val, val_logits)
        avg_loss = running_loss / max(len(tr_loader), 1)
        print(
            f"  [Fold {fold_idx} Ep {epoch:02d}] Loss: {avg_loss:.4f} | "
            f"Acc: {m['accuracy']*100:5.2f}% | F1: {m['f1_score']*100:5.2f}% | "
            f"EER: {m['eer_percent']:5.2f}% | minDCF: {m['min_dcf']:.4f}"
        )

        if m["eer_percent"] < best_eer:
            best_eer = m["eer_percent"]
            best_logits = val_logits
            best_labels = y_val
            best_metrics = m
            best_metrics["fold"] = fold_idx
            best_metrics["best_epoch"] = epoch
            no_improve = 0
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model_state_dict": model.state_dict(), "metrics": best_metrics}, ckpt_path)
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  -> Early stopping (Fold {fold_idx}, {patience} epoch iyileşme yok).")
                break

    assert best_labels is not None and best_logits is not None and best_metrics is not None
    return best_labels, best_logits, best_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Yöntem 2: 2D Log-Mel ResNet-18 (5-Fold CV)")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--folds", type=int, nargs="*", default=None, help="Çalıştırılacak fold numaraları (örn: 0 1)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg["seed"]))
    device = get_device(cfg["hardware"]["device"])
    print(f"[CİHAZ] Eğitim cihazı: {device}")

    manifests_dir = ROOT / cfg["paths"]["manifests_dir"]
    outputs_dir = ROOT / cfg["paths"]["outputs_dir"] / "results"
    ckpt_dir = ROOT / cfg["paths"]["checkpoints_dir"] / "resnet18"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(manifests_dir / "cv_folds.csv")
    n_folds = int(df["fold"].nunique())
    target_folds = args.folds if args.folds else list(range(n_folds))

    oof_path = outputs_dir / "oof_resnet18.npz"
    if oof_path.exists():
        prev = np.load(oof_path)
        oof_logits = prev["logits"].copy()
        oof_filled = prev["filled"].copy()
    else:
        oof_logits = np.zeros(len(df), dtype=np.float64)
        oof_filled = np.zeros(len(df), dtype=bool)

    results_path = outputs_dir / "resnet18_results.json"
    fold_metrics_map: Dict[int, Dict] = {}
    if results_path.exists():
        import json

        prev_res = json.loads(results_path.read_text(encoding="utf-8"))
        for fm in prev_res.get("fold_metrics", []):
            fold_metrics_map[int(fm["fold"])] = fm

    for fold_idx in target_folds:
        print(f"\n==================== RESNET-18 FOLD {fold_idx}/{n_folds - 1} ====================")
        _, val_logits, m = train_one_fold(
            fold_idx, df, cfg, device, ckpt_dir / f"resnet18_fold{fold_idx}.pt"
        )
        va_mask = (df["fold"].values == fold_idx)
        oof_logits[va_mask] = val_logits
        oof_filled[va_mask] = True
        fold_metrics_map[fold_idx] = m

        # Her fold sonrası ara kayıt (kesintide veri kaybı olmaz)
        np.savez_compressed(
            oof_path,
            y_true=df["label"].values.astype(np.int64),
            logits=oof_logits,
            folds=df["fold"].values.astype(np.int64),
            filled=oof_filled,
        )

    fold_metrics = [fold_metrics_map[k] for k in sorted(fold_metrics_map.keys())]
    summary = aggregate_fold_metrics(fold_metrics)
    overall_oof = (
        evaluate_predictions(df["label"].values[oof_filled], oof_logits[oof_filled])
        if np.any(oof_filled)
        else {}
    )
    save_json(
        {
            "model": "resnet18_logmel",
            "fold_metrics": fold_metrics,
            "summary_mean_std": summary,
            "overall_oof": overall_oof,
        },
        results_path,
    )
    print(f"\n[TAMAM] ResNet-18 sonuçları kaydedildi: {results_path}")


if __name__ == "__main__":
    main()
