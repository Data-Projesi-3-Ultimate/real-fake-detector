"""
Adım 7: Akademik Rapor İçin Otomatik Tablo (Markdown + LaTeX) ve Grafik Üretici.

'outputs/results/' klasöründeki tüm deney sonuçlarını okur ve 'outputs/report_assets/'
altına hocanın raporuna doğrudan kopyalanabilecek şu çıktıları üretir:
  1. table1_5fold_cv_comparison.md / .tex  (Tüm modellerin 5-Fold Mean ± Std karşılaştırması)
  2. table2_cross_domain_ood.md            (In-the-Wild, DFADD, FoR Zero-Shot OOD sonuçları)
  3. table3_codec_stress_fpr.md            (Sıkıştırılmış gerçek seste yanlış alarm FPR%)
  4. fig1_roc_curves.png                   (Tüm modellerin üst üste ROC eğrileri)
  5. fig2_confusion_matrices.png           (En önemli 4 modelin yan yana Confusion Matrix'i)
  6. fig3_calibration_reliability.png      (Kalibrasyon Öncesi vs. Sonrası Güvenilirlik Diyagramı)
  7. fig4_wavlm_layer_weights_xai.png      (Önerilen modelin 13 WavLM katmanı önem ağırlıkları - XAI)
  8. fig5_codec_fpr_comparison.png         (Telefon/WhatsApp/Gürültü altında FPR karşılaştırması)

Kullanım:
  python scripts/07_generate_report_assets.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.metrics import logits_to_probs
from src.utils import load_config

DISPLAY_NAMES = {
    "knn": "k-NN (MFCC+LFCC)",
    "random_forest": "Random Forest (MFCC+LFCC)",
    "lightgbm": "LightGBM (MFCC+LFCC)",
    "resnet18_logmel": "2D CNN ResNet-18 (Log-Mel)",
    "wavlm_baseline": "WavLM-Base+ Baseline (Frozen)",
    "wavlm_proposed": "Proposed CA-WavLM-LoRA (Raw)",
    "wavlm_proposed_calibrated": "Proposed CA-WavLM-LoRA (Calibrated)",
    "proposed_ca_wavlm_lora": "Proposed CA-WavLM-LoRA (Raw)",
    "proposed_ca_wavlm_lora_calibrated": "Proposed CA-WavLM-LoRA (Calibrated)",
}


def _fmt_pct(d: Dict, key: str) -> str:
    if key not in d:
        return "-"
    return f"{d[key]['mean']*100:.2f} ± {d[key]['std']*100:.2f}"


def _fmt_raw(d: Dict, key: str, dec: int = 2) -> str:
    if key not in d:
        return "-"
    return f"{d[key]['mean']:.{dec}f} ± {d[key]['std']:.{dec}f}"


def build_table1_cv(results_dir: Path, out_dir: Path) -> None:
    rows: List[Dict[str, str]] = []

    classical_file = results_dir / "classical_ml_results.json"
    if classical_file.exists():
        cdata = json.loads(classical_file.read_text(encoding="utf-8"))
        for mname in ("knn", "random_forest", "lightgbm"):
            if mname in cdata:
                s = cdata[mname]["summary_mean_std"]
                rows.append(
                    {
                        "Model": DISPLAY_NAMES[mname],
                        "Accuracy (%)": _fmt_pct(s, "accuracy"),
                        "Precision (%)": _fmt_pct(s, "precision"),
                        "Recall (%)": _fmt_pct(s, "recall"),
                        "F1-Score (%)": _fmt_pct(s, "f1_score"),
                        "ROC-AUC": _fmt_raw(s, "roc_auc", 4),
                        "EER (%)": _fmt_raw(s, "eer_percent", 2),
                        "minDCF": _fmt_raw(s, "min_dcf", 4),
                        "ECE": _fmt_raw(s, "ece", 4),
                        "C_llr": _fmt_raw(s, "cllr", 4),
                    }
                )

    for fname, mkey in [
        ("resnet18_results.json", "resnet18_logmel"),
        ("wavlm_baseline_results.json", "wavlm_baseline"),
        ("wavlm_proposed_results.json", "wavlm_proposed"),
    ]:
        fpath = results_dir / fname
        if not fpath.exists():
            continue
        data = json.loads(fpath.read_text(encoding="utf-8"))
        s = data.get("summary_mean_std", {})
        if s:
            rows.append(
                {
                    "Model": DISPLAY_NAMES[mkey],
                    "Accuracy (%)": _fmt_pct(s, "accuracy"),
                    "Precision (%)": _fmt_pct(s, "precision"),
                    "Recall (%)": _fmt_pct(s, "recall"),
                    "F1-Score (%)": _fmt_pct(s, "f1_score"),
                    "ROC-AUC": _fmt_raw(s, "roc_auc", 4),
                    "EER (%)": _fmt_raw(s, "eer_percent", 2),
                    "minDCF": _fmt_raw(s, "min_dcf", 4),
                    "ECE": _fmt_raw(s, "ece", 4),
                    "C_llr": _fmt_raw(s, "cllr", 4),
                }
            )
        if mkey == "wavlm_proposed" and "calibrated_summary_mean_std" in data.get("calibration", {}):
            sc = data["calibration"]["calibrated_summary_mean_std"]
            rows.append(
                {
                    "Model": DISPLAY_NAMES["wavlm_proposed_calibrated"],
                    "Accuracy (%)": _fmt_pct(sc, "accuracy"),
                    "Precision (%)": _fmt_pct(sc, "precision"),
                    "Recall (%)": _fmt_pct(sc, "recall"),
                    "F1-Score (%)": _fmt_pct(sc, "f1_score"),
                    "ROC-AUC": _fmt_raw(sc, "roc_auc", 4),
                    "EER (%)": _fmt_raw(sc, "eer_percent", 2),
                    "minDCF": _fmt_raw(sc, "min_dcf", 4),
                    "ECE": _fmt_raw(sc, "ece", 4),
                    "C_llr": _fmt_raw(sc, "cllr", 4),
                }
            )

    if not rows:
        print("[UYARI] Tablo 1 için sonuç JSON dosyası bulunamadı.")
        return

    headers = list(rows[0].keys())
    md_lines = [
        "# Tablo 1: 5-Fold Speaker-Disjoint Çapraz Doğrulama Karşılaştırması (Ortalama ± Std)",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        md_lines.append("| " + " | ".join(r[h] for h in headers) + " |")
    (out_dir / "table1_5fold_cv_comparison.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # LaTeX tablosu
    tex_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{5-Fold Speaker-Disjoint Cross-Validation Comparison (Mean $\pm$ Std).}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccccccc}",
        r"\hline",
        "Model & Acc (\\%) & Prec (\\%) & Rec (\\%) & F1 (\\%) & AUC & EER (\\%) $\\downarrow$ & minDCF $\\downarrow$ & ECE $\\downarrow$ & $C_{llr}$ $\\downarrow$ \\\\",
        r"\hline",
    ]
    for r in rows:
        vals = [r[h].replace("±", r"$\pm$").replace("_", r"\_") for h in headers]
        tex_lines.append(" & ".join(vals) + r" \\")
    tex_lines.extend([r"\hline", r"\end{tabular}%", r"}", r"\end{table*}"])
    (out_dir / "table1_5fold_cv_comparison.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")
    print("[ÜRETİLDİ] Tablo 1 (Markdown + LaTeX)")


def build_table2_ood(results_dir: Path, out_dir: Path) -> None:
    ood_file = results_dir / "cross_domain_ood_results.json"
    if not ood_file.exists():
        return
    data = json.loads(ood_file.read_text(encoding="utf-8"))
    lines = ["# Tablo 2: Çapraz Veri Seti (Zero-Shot Out-of-Domain) Test Sonuçları", ""]
    for ds_name, models in data.items():
        lines.append(f"## {ds_name.upper()}")
        lines.append("| Model | Accuracy (%) | Precision (%) | Recall (%) | F1 (%) | EER (%) ↓ | minDCF ↓ | ECE ↓ | C_llr ↓ |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for mkey, m in models.items():
            dname = DISPLAY_NAMES.get(mkey, mkey)
            lines.append(
                f"| {dname} | {m['accuracy']*100:.2f} | {m['precision']*100:.2f} | "
                f"{m['recall']*100:.2f} | {m['f1_score']*100:.2f} | {m['eer_percent']:.2f} | "
                f"{m['min_dcf']:.4f} | {m['ece']:.4f} | {m['cllr']:.4f} |"
            )
        lines.append("")
    (out_dir / "table2_cross_domain_ood.md").write_text("\n".join(lines), encoding="utf-8")
    print("[ÜRETİLDİ] Tablo 2 (OOD Çapraz Test)")


def plot_roc_and_cm(results_dir: Path, out_dir: Path) -> None:
    oof_candidates = [
        ("knn", results_dir / "oof_knn.npz"),
        ("random_forest", results_dir / "oof_random_forest.npz"),
        ("lightgbm", results_dir / "oof_lightgbm.npz"),
        ("resnet18_logmel", results_dir / "oof_resnet18.npz"),
        ("wavlm_baseline", results_dir / "oof_wavlm_baseline.npz"),
        ("wavlm_proposed_calibrated", results_dir / "oof_wavlm_proposed_calibrated.npz"),
    ]
    # Kalibreli yoksa ham önerileni kullan
    if not oof_candidates[-1][1].exists():
        oof_candidates[-1] = ("wavlm_proposed", results_dir / "oof_wavlm_proposed.npz")

    loaded = []
    for key, p in oof_candidates:
        if p.exists():
            d = np.load(p)
            mask = d["filled"] if "filled" in d else np.ones(len(d["y_true"]), dtype=bool)
            if np.any(mask):
                loaded.append((key, d["y_true"][mask], d["logits"][mask]))

    if not loaded:
        return

    # Fig 1: ROC Curves
    fig, ax = plt.subplots(figsize=(7.5, 6), dpi=200)
    for key, yt, lg in loaded:
        fpr, tpr, _ = roc_curve(yt, lg)
        auc = roc_auc_score(yt, lg)
        ax.plot(fpr, tpr, lw=2.0, label=f"{DISPLAY_NAMES.get(key, key)} (AUC={auc:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6)
    ax.set_title("5-Fold OOF ROC Eğrileri Karşılaştırması")
    ax.set_xlabel("False Positive Rate (Gerçek Sesi Sahte Sanma)")
    ax.set_ylabel("True Positive Rate (Sahte Sesi Yakalama)")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_dir / "fig1_roc_curves.png")
    plt.close(fig)
    print("[ÜRETİLDİ] fig1_roc_curves.png")

    # Fig 2: Confusion Matrices (en fazla 4 ana paradigma)
    preferred = ["lightgbm", "resnet18_logmel", "wavlm_baseline", "wavlm_proposed_calibrated", "wavlm_proposed"]
    cm_items = [item for item in loaded if item[0] in preferred][:4]
    if not cm_items:
        cm_items = loaded[:4]

    n = len(cm_items)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 3.8), dpi=200)
    if n == 1:
        axes = [axes]
    for ax, (key, yt, lg) in zip(axes, cm_items):
        preds = (logits_to_probs(lg) >= 0.5).astype(int)
        cm = confusion_matrix(yt, preds, labels=[0, 1])
        ax.imshow(cm, cmap="Blues")
        ax.set_title(DISPLAY_NAMES.get(key, key), fontsize=9.5)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Real (0)", "Fake (1)"])
        ax.set_yticklabels(["Real (0)", "Fake (1)"])
        ax.set_xlabel("Tahmin")
        ax.set_ylabel("Gerçek")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", color="black", fontsize=10, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_dir / "fig2_confusion_matrices.png")
    plt.close(fig)
    print("[ÜRETİLDİ] fig2_confusion_matrices.png")


def plot_calibration_and_xai(results_dir: Path, out_dir: Path) -> None:
    # Fig 3: Calibration Reliability Diagram (Before vs After Temperature Scaling)
    cal_npz = results_dir / "oof_wavlm_proposed_calibrated.npz"
    if cal_npz.exists():
        d = np.load(cal_npz)
        yt = d["y_true"]
        p_raw = logits_to_probs(d["raw_logits"])
        p_cal = logits_to_probs(d["logits"])

        fig, ax = plt.subplots(figsize=(6.5, 5.5), dpi=200)
        bins = np.linspace(0, 1, 11)
        for probs, lbl, color, marker in [
            (p_raw, "Kalibrasyon Öncesi (Ham)", "#d62728", "o"),
            (p_cal, "Temperature Scaling Sonrası", "#2ca02c", "s"),
        ]:
            xs, ys = [], []
            for i in range(len(bins) - 1):
                m = (probs >= bins[i]) & (probs < bins[i + 1] if i < len(bins) - 2 else probs <= bins[i + 1])
                if np.sum(m) > 0:
                    xs.append(float(np.mean(probs[m])))
                    ys.append(float(np.mean(yt[m])))
            ax.plot(xs, ys, marker=marker, lw=2, label=lbl, color=color)

        ax.plot([0, 1], [0, 1], "k--", label="Mükemmel Kalibrasyon")
        ax.set_title("Güvenilirlik Diyagramı (Reliability Diagram)")
        ax.set_xlabel("Ortalama Tahmin Olasılığı (Confidence)")
        ax.set_ylabel("Gerçek Pozitif Oranı (Accuracy)")
        ax.legend()
        ax.grid(alpha=0.25)
        plt.tight_layout()
        plt.savefig(out_dir / "fig3_calibration_reliability.png")
        plt.close(fig)
        print("[ÜRETİLDİ] fig3_calibration_reliability.png")

    # Fig 4: WavLM 13-Layer Importance (XAI)
    prop_json = results_dir / "wavlm_proposed_results.json"
    if prop_json.exists():
        data = json.loads(prop_json.read_text(encoding="utf-8"))
        if "mean_layer_weights" in data:
            means = np.array(data["mean_layer_weights"])
            stds = np.array(data.get("std_layer_weights", np.zeros_like(means)))
            layers = [f"L{i}" for i in range(len(means))]

            fig, ax = plt.subplots(figsize=(8.5, 4.2), dpi=200)
            ax.bar(layers, means, yerr=stds, capsize=3, color="#1f77b4", alpha=0.85)
            ax.set_title("CA-WavLM-LoRA Öğrenilmiş Katman Önem Ağırlıkları (XAI)")
            ax.set_xlabel("WavLM Katmanı (L0: Akustik CNN Çıkışı -> L12: Üst Fonetik/Anlamsal Katman)")
            ax.set_ylabel("Öğrenilmiş Softmax Ağırlığı")
            ax.grid(axis="y", alpha=0.25)
            plt.tight_layout()
            plt.savefig(out_dir / "fig4_wavlm_layer_weights_xai.png")
            plt.close(fig)
            print("[ÜRETİLDİ] fig4_wavlm_layer_weights_xai.png")


def build_codec_stress_assets(results_dir: Path, out_dir: Path) -> None:
    stress_file = results_dir / "codec_stress_fpr_results.json"
    if not stress_file.exists():
        return
    data = json.loads(stress_file.read_text(encoding="utf-8"))
    profiles = list(data.keys())
    models = list(next(iter(data.values())).keys())

    # Tablo 3 Markdown
    md = [
        "# Tablo 3: Sıkıştırılmış Gerçek Seslerde Yanlış Alarm Oranı (Bonafide FPR % — Düşük Daha İyi)",
        "",
        "| Kanal / Codec Koşulu | " + " | ".join(DISPLAY_NAMES.get(m, m) for m in models) + " |",
        "| --- | " + " | ".join(["---"] * len(models)) + " |",
    ]
    for p in profiles:
        md.append(f"| {p} | " + " | ".join(f"{data[p][m]:.2f}%" for m in models) + " |")
    (out_dir / "table3_codec_stress_fpr.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # Fig 5 Bar Chart
    x = np.arange(len(profiles))
    width = 0.8 / max(len(models), 1)
    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=200)
    for idx, m in enumerate(models):
        vals = [data[p][m] for p in profiles]
        ax.bar(x + idx * width, vals, width=width, label=DISPLAY_NAMES.get(m, m))
    ax.set_xticks(x + width * (len(models) - 1) / 2)
    ax.set_xticklabels(profiles)
    ax.set_ylabel("Gerçek Sesi Sahte Sanma Oranı — FPR (%) ↓")
    ax.set_title("Telefon / VoIP / Gürültü Sıkıştırması Altında Yanlış Alarm Karşılaştırması")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_dir / "fig5_codec_fpr_comparison.png")
    plt.close(fig)
    print("[ÜRETİLDİ] Tablo 3 & fig5_codec_fpr_comparison.png")


def main() -> None:
    parser = argparse.ArgumentParser(description="Rapor Tabloları ve Grafikleri Üretici")
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    results_dir = ROOT / cfg["paths"]["outputs_dir"] / "results"
    out_dir = ROOT / cfg["paths"]["outputs_dir"] / "report_assets"
    out_dir.mkdir(parents=True, exist_ok=True)

    build_table1_cv(results_dir, out_dir)
    build_table2_ood(results_dir, out_dir)
    plot_roc_and_cm(results_dir, out_dir)
    plot_calibration_and_xai(results_dir, out_dir)
    build_codec_stress_assets(results_dir, out_dir)
    print(f"\n[TAMAM] Tüm rapor tabloları ve grafikleri hazır: {out_dir}")


if __name__ == "__main__":
    main()
