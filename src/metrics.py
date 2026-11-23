"""
Değerlendirme metrikleri ve Post-Hoc Skor Kalibrasyonu (Temperature Scaling).

Etiket standardı (TÜM PROJEDE SABİT):
  0 = bonafide (Gerçek insan sesi)
  1 = spoof    (Yapay / Deepfake ses)

Hesaplanan metrikler:
  - Hocanın tahtada istediği zorunlu metrikler:
      Accuracy, Precision, Recall, F1-Score (F-measure)
  - Audio Anti-Spoofing (ASVspoof 5) literatür metrikleri:
      ROC-AUC, EER (Equal Error Rate), minDCF (Track 1),
      ECE (Expected Calibration Error), C_llr (Calibration Cost),
      Bonafide FPR (Gerçek sesi yanlışlıkla sahte sanma oranı)
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def probs_to_logits(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """[0, 1] olasılıklarını güvenli biçimde logit uzayına çevirir."""
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    return logit(p)


def logits_to_probs(logits: np.ndarray) -> np.ndarray:
    """Logit skorlarını [0, 1] olasılıklarına çevirir."""
    return expit(np.asarray(logits, dtype=np.float64))


def compute_eer(y_true: np.ndarray, y_score: np.ndarray) -> Tuple[float, float]:
    """
    Equal Error Rate (EER) ve EER eşik değerini hesaplar.
    y_score büyüdükçe 'spoof (1)' olasılığı artar.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    if len(np.unique(y_true)) < 2:
        return float("nan"), 0.5

    fpr, tpr, thresholds = roc_curve(y_true, y_score, pos_label=1)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    eer = float(0.5 * (fpr[idx] + fnr[idx]))
    thresh = float(thresholds[idx])
    return eer, thresh


def compute_min_dcf(
    y_true: np.ndarray,
    y_score: np.ndarray,
    p_spoof: float = 0.05,
    c_miss: float = 1.0,
    c_fa: float = 10.0,
) -> float:
    """
    ASVspoof 5 Track 1 standardına uyumlu normalize Minimum Detection Cost Function (minDCF).
      - P_miss (bonafide reddi = gerçek sesi sahte sanma) -> spoof=1 iken FPR
      - P_fa   (spoof kabulü  = sahte sesi gerçek sanma) -> spoof=1 iken FNR
      - Değer aralığı: [0, 1] (düşük olması daha iyidir).
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    if len(np.unique(y_true)) < 2:
        return float("nan")

    fpr, tpr, _ = roc_curve(y_true, y_score, pos_label=1)
    p_miss = fpr          # Gerçek sesin yanlış reddi
    p_fa = 1.0 - tpr      # Sahte sesin yanlış kabulü

    dcf = c_miss * (1.0 - p_spoof) * p_miss + c_fa * p_spoof * p_fa
    c_def = min(c_miss * (1.0 - p_spoof), c_fa * p_spoof)
    return float(np.min(dcf) / max(c_def, 1e-12))


def compute_cllr(y_true: np.ndarray, spoof_logits: np.ndarray) -> float:
    """
    Cost of Log-Likelihood Ratios (C_llr — Brümmer & du Preez, 2006 / ASVspoof 5).
    Skor kalibrasyon kalitesini ölçer:
      - 0.0'a yakın: mükemmel ayırt etme + mükemmel kalibrasyon
      - 1.0: bilgi vermeyen rastgele tahmin
      - > 1.0: aşırı özgüvenli (miscalibrated) tehlikeli model!
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    # bonafide lehine LLR = -spoof_logit
    llr_bona = -np.asarray(spoof_logits, dtype=np.float64)
    bona_scores = llr_bona[y_true == 0]
    spoof_scores = llr_bona[y_true == 1]

    if len(bona_scores) == 0 or len(spoof_scores) == 0:
        return float("nan")

    c_bona = np.mean(np.logaddexp(0.0, -bona_scores)) / np.log(2.0)
    c_spoof = np.mean(np.logaddexp(0.0, spoof_scores)) / np.log(2.0)
    return float(0.5 * (c_bona + c_spoof))


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error (ECE) — olasılık güvenilirlik hatası (0 en iyi)."""
    y_true = np.asarray(y_true, dtype=np.int64)
    probs = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return float("nan")

    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        count = int(np.sum(mask))
        if count > 0:
            acc = float(np.mean(y_true[mask]))
            conf = float(np.mean(probs[mask]))
            ece += (count / n) * abs(acc - conf)
    return float(ece)


class TemperatureScaler:
    """
    Post-hoc Temperature Scaling kalibrasyonu (Guo et al., 2017; ASVspoof 5 kalibrasyon
    açığına doğrudan çözüm).

    Doğrulama (validation) logit'leri üzerinde tek bir pozitif sıcaklık parametresi T
    öğrenir: calibrated_logit = raw_logit / T.
    Sıralamayı (EER ve ROC-AUC) bozmadan C_llr ve ECE hatalarını ciddi biçimde düşürür.
    """

    def __init__(self, temperature: float = 1.0) -> None:
        self.temperature = float(temperature)

    def fit(self, val_logits: np.ndarray, y_val: np.ndarray) -> "TemperatureScaler":
        logits = np.asarray(val_logits, dtype=np.float64)
        y = np.asarray(y_val, dtype=np.float64)

        def nll(log_t: float) -> float:
            t = np.exp(log_t)
            scaled = logits / t
            # Stabil binary cross-entropy: max(s,0) - s*y + log(1 + exp(-|s|))
            loss = np.maximum(scaled, 0.0) - scaled * y + np.log1p(np.exp(-np.abs(scaled)))
            return float(np.mean(loss))

        res = minimize_scalar(nll, bounds=(-2.5, 3.0), method="bounded")
        self.temperature = float(np.exp(res.x))
        return self

    def transform_logits(self, raw_logits: np.ndarray) -> np.ndarray:
        return np.asarray(raw_logits, dtype=np.float64) / max(self.temperature, 1e-6)

    def transform_probs(self, raw_logits: np.ndarray) -> np.ndarray:
        return logits_to_probs(self.transform_logits(raw_logits))


def evaluate_predictions(
    y_true: np.ndarray,
    raw_logits: np.ndarray,
    threshold_prob: float = 0.5,
) -> Dict[str, Any]:
    """
    Tek seferde hem hocanın zorunlu veri bilimi metriklerini hem ASVspoof 5
    ses adli bilişim metriklerini sözlük olarak döndürür.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    raw_logits = np.asarray(raw_logits, dtype=np.float64)
    probs = logits_to_probs(raw_logits)
    preds = (probs >= threshold_prob).astype(np.int64)

    cm = confusion_matrix(y_true, preds, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    eer, eer_thresh_logit = compute_eer(y_true, raw_logits)
    min_dcf = compute_min_dcf(y_true, raw_logits)
    cllr = compute_cllr(y_true, raw_logits)
    ece = compute_ece(y_true, probs)

    try:
        auc = float(roc_auc_score(y_true, raw_logits))
    except ValueError:
        auc = float("nan")

    bonafide_fpr = float(fp / max(fp + tn, 1))
    spoof_fnr = float(fn / max(fn + tp, 1))

    return {
        # Hocanın tahtadaki zorunlu metrikleri
        "accuracy": float(accuracy_score(y_true, preds)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1_score": float(f1_score(y_true, preds, zero_division=0)),
        "f1_macro": float(f1_score(y_true, preds, average="macro", zero_division=0)),
        # Literatür metrikleri
        "roc_auc": auc,
        "eer": eer,
        "eer_percent": float(eer * 100.0) if np.isfinite(eer) else float("nan"),
        "eer_threshold_logit": eer_thresh_logit,
        "min_dcf": min_dcf,
        "ece": ece,
        "cllr": cllr,
        # Hata ayrımı
        "bonafide_fpr": bonafide_fpr,
        "spoof_fnr": spoof_fnr,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "n_samples": int(len(y_true)),
    }
