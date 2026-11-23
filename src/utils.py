"""Ortak yardımcı fonksiyonlar: seed, config okuma, cihaz seçimi, JSON kayıt ve fold özetleme."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import yaml


def load_config(config_path: str | Path = "config.yaml") -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_device(device_cfg: str = "auto"):
    import torch

    if device_cfg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_cfg)


def save_json(data: Dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def aggregate_fold_metrics(fold_metrics: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    """5 Fold'un metriklerinden Ortalama (mean) ve Standart Sapma (std) tablosu çıkarır."""
    keys = [
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "f1_macro",
        "roc_auc",
        "eer_percent",
        "min_dcf",
        "ece",
        "cllr",
        "bonafide_fpr",
        "spoof_fnr",
    ]
    summary: Dict[str, Dict[str, float]] = {}
    for k in keys:
        vals = [float(m[k]) for m in fold_metrics if k in m and np.isfinite(m[k])]
        if vals:
            summary[k] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            }
    return summary
