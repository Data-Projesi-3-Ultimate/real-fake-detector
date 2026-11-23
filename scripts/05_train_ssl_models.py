"""
Adım 5 — Yöntem 3 (WavLM Baseline) ve Yöntem 4 (ÖNERİLEN: CA-WavLM-LoRA + Kalibrasyon).

Özellikler:
  - 16 GB GPU için fp16 (AMP) + Gradient Accumulation (batch 16 x 2 = efektif 32)
  - Yöntem 3 (--mode baseline): Dondurulmuş WavLM-Base+ (son katman) + MLP
  - Yöntem 4 (--mode proposed):
      * Codec/Telefon/VoIP kanal artırmalı eğitim (gerçek seslerde FPR düşüşü)
      * 13 Katmanlı Öğrenilebilir Füzyon (XAI katman ağırlıkları kaydedilir)
      * LoRA (r=8, alpha=16) parametre-verimli ince ayar
      * Attentive Statistics Pooling + Label-Smoothed BCE Loss
      * Sızıntısız Cross-Fold Post-Hoc Temperature Scaling Kalibrasyonu (C_llr & ECE iyileştirmesi)

Kullanım:
  python scripts/05_train_ssl_models.py --mode baseline
  python scripts/05_train_ssl_models.py --mode proposed
  python scripts/05_train_ssl_models.py --mode both
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
from src.metrics import TemperatureScaler, evaluate_predictions
from src.models import CodecAwareWavLMLoRA, WavLMBaseline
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


class SmoothedBCEWithLogitsLoss(nn.Module):
    """Aşırı özgüveni (miscalibration) azaltan Label-Smoothed Binary Cross Entropy."""

    def __init__(self, smoothing: float = 0.05) -> None:
        super().__init__()
        self.smoothing = float(smoothing)
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if self.smoothing > 0.0:
            targets = targets * (1.0 - self.smoothing) + 0.5 * self.smoothing
        return self.bce(logits, targets)


@torch.no_grad()
def evaluate_loader(
    model: nn.Module, loader: DataLoader, device: torch.device, use_fp16: bool
) -> Tuple[np.ndarray, np.ndarray]:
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
    mode: str,
    fold_idx: int,
    df: pd.DataFrame,
    cfg: Dict,
    device: torch.device,
    ckpt_path: Path,
    ablation_no_codec: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Dict, Optional[List[float]]]:
    aud = cfg["audio"]
    s_cfg = cfg["ssl"]
    hw = cfg["hardware"]
    use_fp16 = bool(hw["use_fp16"]) and device.type == "cuda"
    is_proposed = (mode == "proposed")

    tr_df = df[df["fold"] != fold_idx].reset_index(drop=True)
    va_df = df[df["fold"] == fold_idx].reset_index(drop=True)

    tr_ds = AudioDeepfakeDataset(
        tr_df,
        mode="raw",
        sample_rate=int(aud["sample_rate"]),
        duration_sec=float(aud["duration_sec"]),
        rms_target_db=float(aud["rms_target_db"]),
        trim_silence=bool(aud["trim_silence"]),
        trim_top_db=float(aud["trim_top_db"]),
        is_train=True,
        augment_codec=(is_proposed and not ablation_no_codec),
        codec_aug_prob=float(s_cfg["codec_aug_prob"]),
        seed=int(cfg["seed"]) + fold_idx,
    )
    va_ds = AudioDeepfakeDataset(
        va_df,
        mode="raw",
        sample_rate=int(aud["sample_rate"]),
        duration_sec=float(aud["duration_sec"]),
        rms_target_db=float(aud["rms_target_db"]),
        trim_silence=bool(aud["trim_silence"]),
        trim_top_db=float(aud["trim_top_db"]),
        is_train=False,
        augment_codec=False,
        seed=int(cfg["seed"]) + fold_idx,
    )

    tr_loader = DataLoader(
        tr_ds,
        batch_size=int(s_cfg["batch_size"]),
        shuffle=True,
        num_workers=int(hw["num_workers"]),
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    va_loader = DataLoader(
        va_ds,
        batch_size=int(s_cfg["batch_size"]),
        shuffle=False,
        num_workers=int(hw["num_workers"]),
        pin_memory=(device.type == "cuda"),
    )

    if is_proposed:
        model = CodecAwareWavLMLoRA(
            model_name=str(s_cfg["model_name"]),
            lora_r=int(s_cfg["lora_r"]),
            lora_alpha=int(s_cfg["lora_alpha"]),
            lora_dropout=float(s_cfg["lora_dropout"]),
        ).to(device)
        lr = float(s_cfg["proposed_lr"])
        criterion: nn.Module = SmoothedBCEWithLogitsLoss(smoothing=float(s_cfg["label_smoothing"]))
        p_sum = model.get_parameter_summary()
        print(
            f"  [CA-WavLM-LoRA] Toplam param: {p_sum['total_params']:,} | "
            f"Eğitilebilir: {p_sum['trainable_params']:,} (%{p_sum['trainable_percent']:.2f})"
        )
    else:
        model = WavLMBaseline(model_name=str(s_cfg["model_name"])).to(device)
        lr = float(s_cfg["baseline_lr"])
        criterion = nn.BCEWithLogitsLoss()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params, lr=lr, weight_decay=float(s_cfg["weight_decay"])
    )
    epochs = int(s_cfg["epochs"])
    grad_accum = int(s_cfg["grad_accum_steps"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = make_grad_scaler(use_fp16, device)

    best_eer = 999.0
    best_logits = None
    best_labels = None
    best_metrics = None
    best_layer_w = None
    no_improve = 0
    patience = int(s_cfg["patience"])

    for epoch in range(1, epochs + 1):
        model.train()
        if not is_proposed:
            model.backbone.eval()  # Baseline'da dondurulmuş backbone eval modunda kalmalı

        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        pbar = tqdm(tr_loader, desc=f"{mode.upper()} Fold {fold_idx} | Ep {epoch}/{epochs}", leave=False)
        for step, (x, y) in enumerate(pbar, start=1):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            with autocast_ctx(use_fp16, device):
                logits = model(x)
                loss = criterion(logits, y) / grad_accum

            scaler.scale(loss).backward()

            if (step % grad_accum == 0) or (step == len(tr_loader)):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            running_loss += float(loss.item() * grad_accum)
            pbar.set_postfix(loss=f"{loss.item() * grad_accum:.4f}")

        scheduler.step()
        y_val, val_logits = evaluate_loader(model, va_loader, device, use_fp16)
        m = evaluate_predictions(y_val, val_logits)
        avg_loss = running_loss / max(len(tr_loader), 1)
        print(
            f"  [{mode.upper()} Fold {fold_idx} Ep {epoch:02d}] Loss: {avg_loss:.4f} | "
            f"Acc: {m['accuracy']*100:5.2f}% | F1: {m['f1_score']*100:5.2f}% | "
            f"EER: {m['eer_percent']:5.2f}% | minDCF: {m['min_dcf']:.4f} | C_llr: {m['cllr']:.4f}"
        )

        if m["eer_percent"] < best_eer:
            best_eer = m["eer_percent"]
            best_logits = val_logits
            best_labels = y_val
            best_metrics = m
            best_metrics["fold"] = fold_idx
            best_metrics["best_epoch"] = epoch
            best_layer_w = model.get_layer_weights() if is_proposed else None
            no_improve = 0

            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "mode": mode,
                    "model_name": str(s_cfg["model_name"]),
                    "lora_r": int(s_cfg["lora_r"]),
                    "lora_alpha": int(s_cfg["lora_alpha"]),
                    "lora_dropout": float(s_cfg["lora_dropout"]),
                    "model_state_dict": model.state_dict(),
                    "metrics": best_metrics,
                    "layer_weights": best_layer_w,
                },
                ckpt_path,
            )
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  -> Early stopping (Fold {fold_idx}, {patience} epoch iyileşme yok).")
                break

    assert best_labels is not None and best_logits is not None and best_metrics is not None
    return best_labels, best_logits, best_metrics, best_layer_w


def run_mode(mode: str, target_folds: Optional[List[int]], cfg: Dict, device: torch.device, ablation_no_codec: bool) -> None:
    manifests_dir = ROOT / cfg["paths"]["manifests_dir"]
    outputs_dir = ROOT / cfg["paths"]["outputs_dir"] / "results"
    ckpt_dir = ROOT / cfg["paths"]["checkpoints_dir"] / f"wavlm_{mode}"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(manifests_dir / "cv_folds.csv")
    n_folds = int(df["fold"].nunique())
    folds_to_run = target_folds if target_folds else list(range(n_folds))

    tag = f"wavlm_{mode}" + ("_nocodec" if (mode == "proposed" and ablation_no_codec) else "")
    oof_path = outputs_dir / f"oof_{tag}.npz"
    results_path = outputs_dir / f"{tag}_results.json"

    if oof_path.exists():
        prev = np.load(oof_path)
        oof_logits = prev["logits"].copy()
        oof_filled = prev["filled"].copy()
    else:
        oof_logits = np.zeros(len(df), dtype=np.float64)
        oof_filled = np.zeros(len(df), dtype=bool)

    fold_metrics_map: Dict[int, Dict] = {}
    layer_weights_map: Dict[int, List[float]] = {}
    if results_path.exists():
        prev_res = json.loads(results_path.read_text(encoding="utf-8"))
        for fm in prev_res.get("fold_metrics", []):
            fold_metrics_map[int(fm["fold"])] = fm
        for k, v in prev_res.get("fold_layer_weights", {}).items():
            layer_weights_map[int(k)] = v

    for fold_idx in folds_to_run:
        print(f"\n==================== {tag.upper()} FOLD {fold_idx}/{n_folds - 1} ====================")
        _, val_logits, m, layer_w = train_one_fold(
            mode,
            fold_idx,
            df,
            cfg,
            device,
            ckpt_dir / f"{tag}_fold{fold_idx}.pt",
            ablation_no_codec=ablation_no_codec,
        )
        va_mask = (df["fold"].values == fold_idx)
        oof_logits[va_mask] = val_logits
        oof_filled[va_mask] = True
        fold_metrics_map[fold_idx] = m
        if layer_w is not None:
            layer_weights_map[fold_idx] = layer_w

        np.savez_compressed(
            oof_path,
            y_true=df["label"].values.astype(np.int64),
            logits=oof_logits,
            folds=df["fold"].values.astype(np.int64),
            filled=oof_filled,
        )

    fold_metrics = [fold_metrics_map[k] for k in sorted(fold_metrics_map.keys())]
    summary = aggregate_fold_metrics(fold_metrics)
    y_all = df["label"].values.astype(np.int64)
    fold_arr = df["fold"].values.astype(np.int64)

    overall_oof_raw = evaluate_predictions(y_all[oof_filled], oof_logits[oof_filled]) if np.any(oof_filled) else {}

    # Sızıntısız Cross-Fold Temperature Scaling Kalibrasyonu (tüm fold'lar doluysa)
    calibration_report: Dict = {}
    if np.all(oof_filled):
        cal_oof_logits = np.zeros_like(oof_logits)
        fold_temps: Dict[str, float] = {}
        cal_fold_metrics = []
        for f in range(n_folds):
            # Fold f'in sıcaklığı yalnızca DİĞER 4 fold'un logit'lerinden öğrenilir (sıfır sızıntı!)
            fit_mask = fold_arr != f
            eval_mask = fold_arr == f
            ts = TemperatureScaler().fit(oof_logits[fit_mask], y_all[fit_mask])
            fold_temps[f"fold_{f}"] = ts.temperature
            cal_oof_logits[eval_mask] = ts.transform_logits(oof_logits[eval_mask])
            cm = evaluate_predictions(y_all[eval_mask], cal_oof_logits[eval_mask])
            cm["fold"] = f
            cal_fold_metrics.append(cm)

        # Harici OOD test setleri için global sıcaklık T
        global_ts = TemperatureScaler().fit(oof_logits, y_all)
        overall_oof_cal = evaluate_predictions(y_all, cal_oof_logits)
        calibration_report = {
            "global_temperature": global_ts.temperature,
            "fold_temperatures": fold_temps,
            "before_calibration": {
                "ece": overall_oof_raw["ece"],
                "cllr": overall_oof_raw["cllr"],
                "eer_percent": overall_oof_raw["eer_percent"],
            },
            "after_calibration": {
                "ece": overall_oof_cal["ece"],
                "cllr": overall_oof_cal["cllr"],
                "eer_percent": overall_oof_cal["eer_percent"],
            },
            "calibrated_summary_mean_std": aggregate_fold_metrics(cal_fold_metrics),
        }
        np.savez_compressed(
            outputs_dir / f"oof_{tag}_calibrated.npz",
            y_true=y_all,
            logits=cal_oof_logits,
            raw_logits=oof_logits,
            folds=fold_arr,
            global_temperature=global_ts.temperature,
        )
        print(
            f"\n[KALİBRASYON — {tag.upper()}] Global T = {global_ts.temperature:.3f} | "
            f"ECE: {overall_oof_raw['ece']:.4f} -> {overall_oof_cal['ece']:.4f} | "
            f"C_llr: {overall_oof_raw['cllr']:.4f} -> {overall_oof_cal['cllr']:.4f}"
        )

    payload = {
        "model": tag,
        "fold_metrics": fold_metrics,
        "summary_mean_std": summary,
        "overall_oof_raw": overall_oof_raw,
        "calibration": calibration_report,
        "fold_layer_weights": {str(k): v for k, v in sorted(layer_weights_map.items())},
    }
    if layer_weights_map:
        arr_w = np.array([layer_weights_map[k] for k in sorted(layer_weights_map.keys())])
        payload["mean_layer_weights"] = arr_w.mean(axis=0).tolist()
        payload["std_layer_weights"] = arr_w.std(axis=0).tolist()

    save_json(payload, results_path)
    print(f"[TAMAM] {tag} sonuçları kaydedildi: {results_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Yöntem 3 (WavLM Baseline) & Yöntem 4 (Önerilen CA-WavLM-LoRA)")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--mode", type=str, default="both", choices=["baseline", "proposed", "both"])
    parser.add_argument("--folds", type=int, nargs="*", default=None, help="Belirli fold'ları çalıştır (örn: 0 1)")
    parser.add_argument("--ablation-no-codec", action="store_true", help="Ablation: Codec artırmasını kapatarak test et")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg["seed"]))
    device = get_device(cfg["hardware"]["device"])
    print(f"[CİHAZ] Eğitim cihazı: {device}")

    modes = ["baseline", "proposed"] if args.mode == "both" else [args.mode]
    for m in modes:
        run_mode(m, args.folds, cfg, device, ablation_no_codec=args.ablation_no_codec)


if __name__ == "__main__":
    main()
