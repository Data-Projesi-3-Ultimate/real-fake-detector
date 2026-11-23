"""
Adım 3 — Yöntem 1 (Klasik Makine Öğrenmesi): k-NN, Random Forest ve LightGBM.

172 boyutlu akustik/cepstral özellikler (MFCC + Delta + Delta-Delta + LFCC + Spektral)
çıkarılır, önbelleğe alınır ve 'manifests/cv_folds.csv' üzerindeki birebir aynı
5-Fold Speaker-Disjoint bölmelerde 3 klasik sınıflandırıcı eğitilip değerlendirilir.

Kullanım:
  python scripts/03_train_classical_ml.py
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.audio_utils import preprocess_waveform
from src.features import extract_handcrafted_features, get_handcrafted_feature_names
from src.metrics import evaluate_predictions, probs_to_logits
from src.utils import aggregate_fold_metrics, load_config, save_json, set_seed


def _extract_one(args_tuple) -> np.ndarray:
    filepath, sr, dur, rms_db, trim_sil, top_db, n_fft, hop = args_tuple
    y = preprocess_waveform(
        path=filepath,
        target_sr=sr,
        duration_sec=dur,
        rms_target_db=rms_db,
        trim_silence=trim_sil,
        trim_top_db=top_db,
        random_crop=False,  # Klasik ML'de deterministik merkez kırpma
        augment_codec=False,
    )
    return extract_handcrafted_features(y, sr=sr, n_fft=n_fft, hop_length=hop)


def extract_or_load_features(df: pd.DataFrame, cfg: Dict, cache_path: Path, n_jobs: int = 4) -> np.ndarray:
    sig_str = "|".join(df["filepath"].tolist()[:50]) + f"|{len(df)}|{cfg['audio']['trim_silence']}"
    manifest_hash = hashlib.md5(sig_str.encode("utf-8")).hexdigest()

    if cache_path.exists():
        cached = np.load(cache_path, allow_pickle=True)
        if str(cached["manifest_hash"]) == manifest_hash and len(cached["X"]) == len(df):
            print(f"[ÖNBELLEK] Hazır özellikler yüklendi: {cache_path} -> shape {cached['X'].shape}")
            return cached["X"]

    aud = cfg["audio"]
    tasks = [
        (
            fp,
            int(aud["sample_rate"]),
            float(aud["duration_sec"]),
            float(aud["rms_target_db"]),
            bool(aud["trim_silence"]),
            float(aud["trim_top_db"]),
            int(aud["n_fft"]),
            int(aud["hop_length"]),
        )
        for fp in df["filepath"].tolist()
    ]

    print(f"[ÖZELLİK ÇIKARIMI] {len(tasks):,} kayıt için 172 akustik/cepstral özellik çıkarılıyor (n_jobs={n_jobs})...")
    feats = joblib.Parallel(n_jobs=n_jobs)(
        joblib.delayed(_extract_one)(t) for t in tqdm(tasks, desc="MFCC+LFCC+Spektral")
    )
    X = np.vstack(feats).astype(np.float32)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, X=X, manifest_hash=manifest_hash)
    print(f"[KAYDEDİLDİ] Özellik önbelleği: {cache_path} -> shape {X.shape}")
    return X


def build_models(cfg: Dict) -> Dict[str, Pipeline]:
    seed = int(cfg["seed"])
    c_cfg = cfg["classical_ml"]
    return {
        "knn": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    KNeighborsClassifier(
                        n_neighbors=int(c_cfg["knn_neighbors"]),
                        weights="distance",
                        metric="cosine",
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=int(c_cfg["rf_n_estimators"]),
                        max_depth=None,
                        min_samples_leaf=2,
                        n_jobs=-1,
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "lightgbm": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LGBMClassifier(
                        n_estimators=int(c_cfg["lgbm_n_estimators"]),
                        learning_rate=float(c_cfg["lgbm_learning_rate"]),
                        num_leaves=31,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        random_state=seed,
                        n_jobs=-1,
                        verbose=-1,
                    ),
                ),
            ]
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Yöntem 1: Klasik ML (k-NN, RF, LightGBM) 5-Fold CV")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--n-jobs", type=int, default=4, help="Özellik çıkarımında kullanılacak CPU çekirdeği")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg["seed"]))

    manifests_dir = ROOT / cfg["paths"]["manifests_dir"]
    outputs_dir = ROOT / cfg["paths"]["outputs_dir"]
    ckpt_dir = ROOT / cfg["paths"]["checkpoints_dir"] / "classical"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (outputs_dir / "results").mkdir(parents=True, exist_ok=True)

    cv_path = manifests_dir / "cv_folds.csv"
    if not cv_path.exists():
        raise FileNotFoundError(
            f"CV manifesti bulunamadı: {cv_path}\nÖnce 'python scripts/02_prepare_splits_and_eda.py' çalıştırın."
        )

    df = pd.read_csv(cv_path)
    y_all = df["label"].values.astype(np.int64)
    folds = df["fold"].values.astype(np.int64)
    n_folds = int(df["fold"].nunique())

    X = extract_or_load_features(
        df, cfg, outputs_dir / "cache" / "handcrafted_features.npz", n_jobs=args.n_jobs
    )

    all_results: Dict[str, Dict] = {}
    lgbm_importances = []

    for model_name in ("knn", "random_forest", "lightgbm"):
        print(f"\n==================== {model_name.upper()} ({n_folds}-Fold CV) ====================")
        oof_logits = np.zeros(len(df), dtype=np.float64)
        fold_metrics: List[Dict] = []
        best_eer = 999.0
        best_model = None

        for fold_idx in range(n_folds):
            tr_mask = folds != fold_idx
            va_mask = folds == fold_idx

            model = build_models(cfg)[model_name]
            model.fit(X[tr_mask], y_all[tr_mask])
            val_probs = model.predict_proba(X[va_mask])[:, 1]
            val_logits = probs_to_logits(val_probs)
            oof_logits[va_mask] = val_logits

            m = evaluate_predictions(y_all[va_mask], val_logits)
            m["fold"] = fold_idx
            fold_metrics.append(m)

            print(
                f"  Fold {fold_idx} | Acc: {m['accuracy']*100:5.2f}% | F1: {m['f1_score']*100:5.2f}% | "
                f"Prec: {m['precision']*100:5.2f}% | Rec: {m['recall']*100:5.2f}% | "
                f"EER: {m['eer_percent']:5.2f}% | minDCF: {m['min_dcf']:.4f} | C_llr: {m['cllr']:.4f}"
            )

            if model_name == "lightgbm":
                lgbm_importances.append(model.named_steps["clf"].feature_importances_)

            if fold_idx == 0:
                # Codec stres testinde tüm modellerle aynı sızıntısız Fold-0 doğrulama verisi için
                joblib.dump(model, ckpt_dir / f"{model_name}_fold0.joblib")

            if m["eer_percent"] < best_eer:
                best_eer = m["eer_percent"]
                best_model = model

        # En iyi fold modelini OOD çapraz testler için kaydet
        joblib.dump(best_model, ckpt_dir / f"{model_name}_best.joblib")

        overall_oof = evaluate_predictions(y_all, oof_logits)
        summary = aggregate_fold_metrics(fold_metrics)

        np.savez_compressed(
            outputs_dir / "results" / f"oof_{model_name}.npz",
            y_true=y_all,
            logits=oof_logits,
            folds=folds,
        )

        all_results[model_name] = {
            "fold_metrics": fold_metrics,
            "summary_mean_std": summary,
            "overall_oof": overall_oof,
        }
        print(
            f"  --> {model_name.upper()} ORTALAMA | "
            f"Acc: {summary['accuracy']['mean']*100:.2f}±{summary['accuracy']['std']*100:.2f}% | "
            f"F1: {summary['f1_score']['mean']*100:.2f}±{summary['f1_score']['std']*100:.2f}% | "
            f"EER: {summary['eer_percent']['mean']:.2f}±{summary['eer_percent']['std']:.2f}%"
        )

    save_json(all_results, outputs_dir / "results" / "classical_ml_results.json")

    # LightGBM en önemli 25 akustik özellik (raporda tartışma için harika veri!)
    if lgbm_importances:
        mean_imp = np.mean(lgbm_importances, axis=0)
        feat_names = get_handcrafted_feature_names()
        ranked = sorted(zip(feat_names, mean_imp.tolist()), key=lambda x: x[1], reverse=True)
        save_json(
            {"top_features": [{"feature": f, "importance": float(v)} for f, v in ranked[:25]]},
            outputs_dir / "results" / "lgbm_feature_importance.json",
        )

    print(f"\n[TAMAM] Klasik ML sonuçları kaydedildi: {outputs_dir / 'results' / 'classical_ml_results.json'}")


if __name__ == "__main__":
    main()
