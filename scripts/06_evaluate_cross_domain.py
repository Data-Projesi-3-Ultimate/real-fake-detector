"""
Adım 6: Çapraz Veri Seti (Zero-Shot OOD) Değerlendirmesi ve Codec/Sıkıştırma Stres Testi.

Ne yapar?
  1. Eğitilmiş tüm modellerin en iyi fold ağırlıklarını yükler:
       - k-NN, Random Forest, LightGBM
       - 2D Log-Mel ResNet-18
       - WavLM Baseline
       - Önerilen CA-WavLM-LoRA (Ham & Temperature-Calibrated)
  2. Eğitimde HİÇ GÖRÜLMEMİŞ harici test setlerinde (In-the-Wild, DFADD Test, FoR)
     genelleme performansını ölçer.
  3. Codec Stres Testi (Özgün Katkı Kanıtı):
       Doğrulama fold'undaki GERÇEK (bonafide) insan seslerini telefon (G.711),
       WhatsApp/VoIP ve gürültülü kanal bozulmalarından geçirip her modelin
       gerçek sesi yanlışlıkla 'sahte' sanma oranını (Bonafide FPR) ölçer.

Kullanım:
  python scripts/06_evaluate_cross_domain.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.audio_utils import preprocess_waveform
from src.dataset import AudioDeepfakeDataset
from src.features import extract_handcrafted_features
from src.metrics import evaluate_predictions, logits_to_probs, probs_to_logits
from src.models import CodecAwareWavLMLoRA, SpectrogramResNet18, WavLMBaseline
from src.utils import get_device, load_config, save_json, set_seed


def find_best_checkpoint(ckpt_dir: Path, pattern: str) -> Tuple[Optional[Path], int]:
    """Klasördeki fold checkpoint'leri içinden en düşük EER değerine sahip olanı seçer."""
    best_path = None
    best_eer = 999.0
    best_fold = 0
    for p in sorted(ckpt_dir.glob(pattern)):
        state = torch.load(p, map_location="cpu", weights_only=False)
        m = state.get("metrics", {})
        eer = float(m.get("eer_percent", 999.0))
        fold = int(m.get("fold", 0))
        if eer < best_eer:
            best_eer = eer
            best_path = p
            best_fold = fold
    return best_path, best_fold


def sample_balanced_df(df: pd.DataFrame, max_samples: Optional[int], seed: int = 42) -> pd.DataFrame:
    if max_samples is None or len(df) <= max_samples:
        return df.reset_index(drop=True)
    bona = df[df["label"] == 0]
    spoof = df[df["label"] == 1]
    if len(bona) == 0 or len(spoof) == 0:
        return df.sample(n=max_samples, random_state=seed).reset_index(drop=True)
    n_half = min(len(bona), len(spoof), max_samples // 2)
    out = pd.concat(
        [bona.sample(n=n_half, random_state=seed), spoof.sample(n=n_half, random_state=seed)],
        ignore_index=True,
    )
    return out.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def extract_classical_matrix(
    df: pd.DataFrame, cfg: Dict, deterministic_codec_profile: Optional[str] = None
) -> np.ndarray:
    aud = cfg["audio"]
    seed = int(cfg["seed"])
    feats = []
    for idx, fp in enumerate(tqdm(df["filepath"].tolist(), desc="Klasik ML özellik çıkarımı", leave=False)):
        rng = np.random.default_rng(seed + idx)
        y = preprocess_waveform(
            path=fp,
            target_sr=int(aud["sample_rate"]),
            duration_sec=float(aud["duration_sec"]),
            rms_target_db=float(aud["rms_target_db"]),
            trim_silence=bool(aud["trim_silence"]),
            trim_top_db=float(aud["trim_top_db"]),
            random_crop=False,
            augment_codec=False,
            deterministic_codec_profile=deterministic_codec_profile,
            rng=rng,
        )
        feats.append(
            extract_handcrafted_features(
                y, sr=int(aud["sample_rate"]), n_fft=int(aud["n_fft"]), hop_length=int(aud["hop_length"])
            )
        )
    return np.vstack(feats).astype(np.float32)


@torch.no_grad()
def predict_torch_model(
    model: torch.nn.Module,
    df: pd.DataFrame,
    mode: str,
    cfg: Dict,
    device: torch.device,
    deterministic_codec_profile: Optional[str] = None,
) -> np.ndarray:
    aud = cfg["audio"]
    hw = cfg["hardware"]
    ds = AudioDeepfakeDataset(
        df,
        mode=mode,
        sample_rate=int(aud["sample_rate"]),
        duration_sec=float(aud["duration_sec"]),
        rms_target_db=float(aud["rms_target_db"]),
        trim_silence=bool(aud["trim_silence"]),
        trim_top_db=float(aud["trim_top_db"]),
        is_train=False,
        augment_codec=False,
        deterministic_codec_profile=deterministic_codec_profile,
        n_mels=int(aud["n_mels"]),
        n_fft=int(aud["n_fft"]),
        hop_length=int(aud["hop_length"]),
        seed=int(cfg["seed"]),
    )
    bs = int(cfg["cnn_resnet"]["batch_size"]) if mode == "mel" else int(cfg["ssl"]["batch_size"])
    loader = DataLoader(
        ds,
        batch_size=bs,
        shuffle=False,
        num_workers=int(hw["num_workers"]),
        pin_memory=(device.type == "cuda"),
    )

    model.eval()
    use_fp16 = bool(hw["use_fp16"]) and (device.type == "cuda")
    logits_list = []
    for x, _ in tqdm(loader, desc=f"Inference ({mode})", leave=False):
        x = x.to(device, non_blocking=True)
        if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
            ctx = torch.amp.autocast("cuda", enabled=use_fp16)
        else:
            ctx = torch.cuda.amp.autocast(enabled=use_fp16)
        with ctx:
            out = model(x)
        logits_list.append(out.float().cpu().numpy())
    return np.concatenate(logits_list)


def load_all_available_models(cfg: Dict, device: torch.device, prefer_fold0: bool = False) -> Dict:
    ckpt_root = ROOT / cfg["paths"]["checkpoints_dir"]
    results_root = ROOT / cfg["paths"]["outputs_dir"] / "results"
    loaded: Dict[str, Dict] = {}

    # 1. Klasik ML modelleri
    classical_dir = ckpt_root / "classical"
    for cname in ("knn", "random_forest", "lightgbm"):
        p_fold0 = classical_dir / f"{cname}_fold0.joblib"
        p_best = classical_dir / f"{cname}_best.joblib"
        p = p_fold0 if (prefer_fold0 and p_fold0.exists()) else p_best
        if p.exists():
            loaded[cname] = {"type": "classical", "model": joblib.load(p)}
            print(f"[YÜKLENDİ] Klasik ML ({p.name}): {cname}")

    # 2. ResNet-18
    res_f0 = ckpt_root / "resnet18" / "resnet18_fold0.pt"
    if prefer_fold0 and res_f0.exists():
        res_path, res_fold = res_f0, 0
    else:
        res_path, res_fold = find_best_checkpoint(ckpt_root / "resnet18", "resnet18_fold*.pt")
    if res_path is not None:
        state = torch.load(res_path, map_location="cpu", weights_only=False)
        model = SpectrogramResNet18(pretrained=False).to(device)
        model.load_state_dict(state["model_state_dict"])
        loaded["resnet18_logmel"] = {"type": "torch", "mode": "mel", "model": model, "fold": res_fold}
        print(f"[YÜKLENDİ] ResNet-18: {res_path.name}")

    # 3. WavLM Baseline
    base_f0 = ckpt_root / "wavlm_baseline" / "wavlm_baseline_fold0.pt"
    if prefer_fold0 and base_f0.exists():
        base_path, base_fold = base_f0, 0
    else:
        base_path, base_fold = find_best_checkpoint(ckpt_root / "wavlm_baseline", "wavlm_baseline_fold*.pt")
    if base_path is not None:
        state = torch.load(base_path, map_location="cpu", weights_only=False)
        model = WavLMBaseline(model_name=state.get("model_name", cfg["ssl"]["model_name"])).to(device)
        model.load_state_dict(state["model_state_dict"])
        loaded["wavlm_baseline"] = {"type": "torch", "mode": "raw", "model": model, "fold": base_fold}
        print(f"[YÜKLENDİ] WavLM Baseline: {base_path.name}")

    # 4. Proposed CA-WavLM-LoRA
    prop_f0 = ckpt_root / "wavlm_proposed" / "wavlm_proposed_fold0.pt"
    if prefer_fold0 and prop_f0.exists():
        prop_path, prop_fold = prop_f0, 0
    else:
        prop_path, prop_fold = find_best_checkpoint(ckpt_root / "wavlm_proposed", "wavlm_proposed_fold*.pt")
    if prop_path is not None:
        state = torch.load(prop_path, map_location="cpu", weights_only=False)
        model = CodecAwareWavLMLoRA(
            model_name=state.get("model_name", cfg["ssl"]["model_name"]),
            lora_r=int(state.get("lora_r", cfg["ssl"]["lora_r"])),
            lora_alpha=int(state.get("lora_alpha", cfg["ssl"]["lora_alpha"])),
            lora_dropout=float(state.get("lora_dropout", cfg["ssl"]["lora_dropout"])),
        ).to(device)
        model.load_state_dict(state["model_state_dict"])

        # Öğrenilmiş global Temperature değerini yükle
        global_temp = 1.0
        prop_res_file = results_root / "wavlm_proposed_results.json"
        if prop_res_file.exists():
            prop_res = json.loads(prop_res_file.read_text(encoding="utf-8"))
            if prefer_fold0 and "fold_0" in prop_res.get("calibration", {}).get("fold_temperatures", {}):
                global_temp = float(prop_res["calibration"]["fold_temperatures"]["fold_0"])
            else:
                global_temp = float(prop_res.get("calibration", {}).get("global_temperature", 1.0))

        loaded["proposed_ca_wavlm_lora"] = {
            "type": "torch",
            "mode": "raw",
            "model": model,
            "fold": prop_fold,
            "temperature": global_temp,
        }
        print(f"[YÜKLENDİ] Önerilen CA-WavLM-LoRA: {prop_path.name} (T={global_temp:.3f})")

    return loaded


def main() -> None:
    parser = argparse.ArgumentParser(description="Çapraz Veri Seti (OOD) ve Codec Stres Testi")
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg["seed"]))
    device = get_device(cfg["hardware"]["device"])

    manifests_dir = ROOT / cfg["paths"]["manifests_dir"]
    results_dir = ROOT / cfg["paths"]["outputs_dir"] / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    models_dict = load_all_available_models(cfg, device, prefer_fold0=False)
    if not models_dict:
        raise RuntimeError("Hiç eğitilmiş model bulunamadı! Önce 03, 04 ve 05 scriptlerini çalıştırın.")

    max_ood = cfg["cross_domain"]["max_eval_samples_per_dataset"]
    ood_files = {
        "in_the_wild": manifests_dir / "ood_in_the_wild.csv",
        "dfadd_test": manifests_dir / "ood_dfadd_test.csv",
        "for2sec": manifests_dir / "ood_for2sec.csv",
    }

    ood_results: Dict[str, Dict] = {}
    for ds_name, mpath in ood_files.items():
        if not mpath.exists():
            print(f"[ATLANDI] OOD manifesti yok: {mpath}")
            continue

        df_ood = pd.read_csv(mpath)
        df_ood = sample_balanced_df(df_ood, max_ood, seed=int(cfg["seed"]))
        y_true = df_ood["label"].values.astype(np.int64)
        print(f"\n==================== OOD TEST: {ds_name.upper()} ({len(df_ood):,} kayıt) ====================")

        ood_results[ds_name] = {}
        X_classical = None
        if any(v["type"] == "classical" for v in models_dict.values()):
            X_classical = extract_classical_matrix(df_ood, cfg)

        for mname, info in models_dict.items():
            if info["type"] == "classical":
                probs = info["model"].predict_proba(X_classical)[:, 1]
                logits = probs_to_logits(probs)
            else:
                logits = predict_torch_model(info["model"], df_ood, info["mode"], cfg, device)

            metrics_raw = evaluate_predictions(y_true, logits)
            ood_results[ds_name][mname] = metrics_raw
            print(
                f"  {mname:26s} | Acc: {metrics_raw['accuracy']*100:5.2f}% | "
                f"F1: {metrics_raw['f1_score']*100:5.2f}% | EER: {metrics_raw['eer_percent']:5.2f}% | "
                f"C_llr: {metrics_raw['cllr']:.4f} | ECE: {metrics_raw['ece']:.4f}"
            )

            # Önerilen model için Temperature Scaling sonrası kalibreli OOD sonuçları
            if mname == "proposed_ca_wavlm_lora" and "temperature" in info:
                cal_logits = logits / max(float(info["temperature"]), 1e-6)
                metrics_cal = evaluate_predictions(y_true, cal_logits)
                ood_results[ds_name]["proposed_ca_wavlm_lora_calibrated"] = metrics_cal
                print(
                    f"  {'proposed_calibrated':26s} | Acc: {metrics_cal['accuracy']*100:5.2f}% | "
                    f"F1: {metrics_cal['f1_score']*100:5.2f}% | EER: {metrics_cal['eer_percent']:5.2f}% | "
                    f"C_llr: {metrics_cal['cllr']:.4f} | ECE: {metrics_cal['ece']:.4f}"
                )

    save_json(ood_results, results_dir / "cross_domain_ood_results.json")

    # =========================================================================
    # CODEC & TELEFON SIKIŞTIRMA STRES TESTİ (GERÇEK SESTE YANLIŞ ALARM / FPR)
    # =========================================================================
    cv_path = manifests_dir / "cv_folds.csv"
    if cv_path.exists():
        # Sıfır veri sızıntısı için tüm modellerin Fold-0 ağırlıkları yalnızca Fold-0 gerçek seslerde test edilir
        print("\n[CODEC STRES TESTİ] Sızıntısız kıyaslama için Fold-0 modelleri yükleniyor...")
        del models_dict
        if device.type == "cuda":
            torch.cuda.empty_cache()
        stress_models = load_all_available_models(cfg, device, prefer_fold0=True)

        df_cv = pd.read_csv(cv_path)
        bona_val = df_cv[(df_cv["fold"] == 0) & (df_cv["label"] == 0)].reset_index(drop=True)
        stress_n = min(len(bona_val), int(cfg["cross_domain"]["codec_stress_samples"]))
        bona_sub = bona_val.sample(n=stress_n, random_state=int(cfg["seed"])).reset_index(drop=True)

        profiles = [None, "telephony_g711", "voip_whatsapp", "noisy_channel"]
        profile_names = {
            None: "clean_bonafide",
            "telephony_g711": "telephony_g711",
            "voip_whatsapp": "voip_whatsapp",
            "noisy_channel": "noisy_channel",
        }

        print(f"\n==================== CODEC STRES TESTİ (Bonafide FPR — {stress_n} Gerçek Ses) ====================")
        codec_stress_results: Dict[str, Dict[str, float]] = {}

        for prof in profiles:
            pname = profile_names[prof]
            codec_stress_results[pname] = {}
            X_stress = None
            if any(v["type"] == "classical" for v in stress_models.values()):
                X_stress = extract_classical_matrix(bona_sub, cfg, deterministic_codec_profile=prof)

            for mname, info in stress_models.items():
                if info["type"] == "classical":
                    probs = info["model"].predict_proba(X_stress)[:, 1]
                else:
                    logits = predict_torch_model(
                        info["model"], bona_sub, info["mode"], cfg, device, deterministic_codec_profile=prof
                    )
                    if mname == "proposed_ca_wavlm_lora" and "temperature" in info:
                        logits = logits / max(float(info["temperature"]), 1e-6)
                    probs = logits_to_probs(logits)

                fpr = float(np.mean(probs >= 0.5))
                codec_stress_results[pname][mname] = round(fpr * 100.0, 2)

            print(f"  [{pname:16s}] Yanlış Alarm (FPR %): {codec_stress_results[pname]}")

        save_json(codec_stress_results, results_dir / "codec_stress_fpr_results.json")

    print(f"\n[TAMAM] Tüm çapraz test ve stres testi çıktıları kaydedildi: {results_dir}")


if __name__ == "__main__":
    main()
