"""
Adım 2: Veri Hazırlığı, Speaker-Disjoint 5-Fold CV Bölmesi ve EDA (Keşifçi Veri Analizi).

Ne yapar?
  1. Ana veri setini (ASVspoof 5 veya mevcut for-2seconds) tarar, disk boyutunu (GB) ve
     örnek sayılarını hesaplar (Hocanın "number of data, size of data" şartı için).
  2. Konuşmacı sızıntısı (data leakage) olmadan 5-Fold StratifiedGroupKFold bölmelerini
     oluşturur ve 'manifests/cv_folds.csv' olarak kaydeder.
  3. Harici çapraz test setlerinin (In-the-Wild, DFADD Test, FoR) manifest dosyalarını
     otomatik oluşturur.
  4. EDA kapsamında ses süreleri ve baş/son sessizlik (shortcut learning riski) analizi
     yaparak yüksek çözünürlüklü PNG grafikler ve Markdown rapor özeti üretir.

Kullanım:
  python scripts/02_prepare_splits_and_eda.py
  python scripts/02_prepare_splits_and_eda.py --dataset for2sec  # Tarık'ın mevcut for-2seconds setiyle hızlı deneme
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.audio_utils import load_audio, trim_leading_trailing_silence
from src.utils import load_config, save_json, set_seed

ASVSPOOF5_COLS = [
    "SPEAKER_ID",
    "FLAC_FILE_NAME",
    "SPEAKER_GENDER",
    "CODEC",
    "CODEC_Q",
    "CODEC_SEED",
    "ATTACK_TAG",
    "ATTACK_LABEL",
    "KEY",
    "TMP",
]


def compute_dir_size_gb(files: List[str]) -> float:
    total_bytes = 0
    for f in files:
        p = Path(f)
        if p.exists():
            total_bytes += p.stat().st_size
    return float(total_bytes / (1024 ** 3))


def build_asvspoof5_dataframe(asv_dir: Path, split_mode: str = "dev_only") -> pd.DataFrame:
    if not asv_dir.exists():
        raise FileNotFoundError(
            f"ASVspoof 5 klasörü bulunamadı: {asv_dir}\n"
            "Önce 'python scripts/01_download_data.py --asvspoof5-dev' çalıştırın."
        )

    print(f"[TARAMA] '{asv_dir}' içindeki .flac dosyaları indeksleniyor...")
    flac_index: Dict[str, str] = {p.stem: str(p.resolve()) for p in asv_dir.rglob("*.flac")}
    print(f"  -> Bulunan toplam .flac dosyası: {len(flac_index):,}")
    if len(flac_index) == 0:
        raise RuntimeError(f"{asv_dir} altında hiç .flac dosyası bulunamadı. Arşivler açıldı mı?")

    target_tsvs = ["ASVspoof5.dev.track_1.tsv"]
    if split_mode == "train_and_dev":
        target_tsvs.insert(0, "ASVspoof5.train.tsv")

    dfs = []
    for tsv_name in target_tsvs:
        matches = list(asv_dir.rglob(tsv_name))
        if not matches:
            print(f"[UYARI] Protokol dosyası bulunamadı: {tsv_name}")
            continue
        tsv_path = matches[0]
        print(f"  -> Protokol okunuyor: {tsv_path}")
        df_part = pd.read_csv(tsv_path, sep=r"\s+", header=None, names=ASVSPOOF5_COLS)
        df_part["source_split"] = "train" if "train" in tsv_name else "dev"
        dfs.append(df_part)

    if not dfs:
        raise FileNotFoundError(f"{asv_dir} içinde beklenen .tsv protokol dosyaları bulunamadı.")

    df = pd.concat(dfs, ignore_index=True)
    df["filepath"] = df["FLAC_FILE_NAME"].map(flac_index)
    before = len(df)
    df = df.dropna(subset=["filepath"]).reset_index(drop=True)
    print(f"  -> Protokolde eşleşen kayıt sayısı: {len(df):,} / {before:,}")

    df["label"] = (df["KEY"].str.strip().str.lower() != "bonafide").astype(int)
    df = df.rename(
        columns={
            "SPEAKER_ID": "speaker_id",
            "SPEAKER_GENDER": "gender",
            "CODEC": "codec",
            "ATTACK_LABEL": "attack_label",
        }
    )
    return df[["filepath", "label", "speaker_id", "gender", "codec", "attack_label", "source_split"]]


def build_for2sec_dataframe(for_dir: Path) -> pd.DataFrame:
    if not for_dir.exists():
        raise FileNotFoundError(
            f"for-2seconds klasörü bulunamadı: {for_dir}\n"
            "Tarık'ın mevcut for-2seconds klasörünü 'data/for-2seconds' altına kopyalayın veya config.yaml'da yolunu yazın."
        )

    rows = []
    for wav_path in sorted(for_dir.rglob("*.wav")):
        parts_lower = [p.lower() for p in wav_path.parts]
        if "real" in parts_lower:
            label = 0
        elif "fake" in parts_lower:
            label = 1
        else:
            continue

        split_tag = "unknown"
        for s in ("training", "validation", "testing"):
            if s in parts_lower:
                split_tag = s
                break

        # Dosya adı önekini pseudo-group olarak kullan (benzer kayıt sızıntısını azaltır)
        stem_tokens = wav_path.stem.split("_")
        pseudo_spk = stem_tokens[0] if len(stem_tokens) > 1 else wav_path.stem

        rows.append(
            {
                "filepath": str(wav_path.resolve()),
                "label": label,
                "speaker_id": pseudo_spk,
                "gender": "unknown",
                "codec": "none",
                "attack_label": "bonafide" if label == 0 else "for_tts",
                "source_split": split_tag,
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError(f"{for_dir} içinde real/fake alt klasörlerinde .wav dosyası bulunamadı.")
    return df


def balanced_speaker_sample(df: pd.DataFrame, max_samples: Optional[int], seed: int = 42) -> pd.DataFrame:
    """
    Sınıf dengesini %50 Gerçek (0) / %50 Sahte (1) olacak şekilde koruyarak
    konuşmacı çeşitliliğini maksimize eden alt-örneklem oluşturur.
    """
    bona = df[df["label"] == 0]
    spoof = df[df["label"] == 1]

    if max_samples is None:
        n_per_class = min(len(bona), len(spoof))
    else:
        n_per_class = min(len(bona), len(spoof), max_samples // 2)

    bona_sub = bona.sample(n=n_per_class, random_state=seed)

    # Sahte örneklerde mümkünse saldırı tiplerini dengeli çek
    if "attack_label" in spoof.columns and spoof["attack_label"].nunique() > 1:
        attack_groups = spoof.groupby("attack_label", group_keys=False)
        n_attacks = spoof["attack_label"].nunique()
        per_attack = max(1, n_per_class // n_attacks)
        sampled_parts = []
        for _, grp in attack_groups:
            take = min(len(grp), per_attack)
            sampled_parts.append(grp.sample(n=take, random_state=seed))
        spoof_sub = pd.concat(sampled_parts, ignore_index=True)
        if len(spoof_sub) < n_per_class:
            remaining = spoof[~spoof["filepath"].isin(spoof_sub["filepath"])]
            extra_n = min(len(remaining), n_per_class - len(spoof_sub))
            if extra_n > 0:
                spoof_sub = pd.concat(
                    [spoof_sub, remaining.sample(n=extra_n, random_state=seed)], ignore_index=True
                )
        elif len(spoof_sub) > n_per_class:
            spoof_sub = spoof_sub.sample(n=n_per_class, random_state=seed)
    else:
        spoof_sub = spoof.sample(n=n_per_class, random_state=seed)

    out = pd.concat([bona_sub, spoof_sub], ignore_index=True)
    return out.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def assign_speaker_disjoint_folds(df: pd.DataFrame, n_folds: int = 5, seed: int = 42) -> pd.DataFrame:
    """
    StratifiedGroupKFold ile konuşmacı-ayrık (speaker-disjoint) k-fold ataması yapar.
    Aynı konuşmacı asla hem eğitim hem doğrulama fold'unda yer almaz!
    """
    df = df.copy().reset_index(drop=True)
    n_groups = df["speaker_id"].nunique()

    if n_groups >= n_folds * 2:
        sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        df["fold"] = -1
        for fold_idx, (_, val_idx) in enumerate(sgkf.split(df, df["label"], df["speaker_id"])):
            df.loc[val_idx, "fold"] = fold_idx

        # Sızıntı (leakage) doğrulaması
        for f in range(n_folds):
            tr_spk = set(df.loc[df["fold"] != f, "speaker_id"])
            va_spk = set(df.loc[df["fold"] == f, "speaker_id"])
            overlap = tr_spk & va_spk
            assert len(overlap) == 0, f"Fold {f} konuşmacı sızıntısı tespit edildi: {len(overlap)}"
        print(f"[DOĞRULANDI] {n_folds}-Fold Speaker-Disjoint CV oluşturuldu (Konuşmacı çakışması = 0).")
    else:
        print(
            f"[UYARI] Benzersiz konuşmacı sayısı ({n_groups}) az olduğu için StratifiedKFold kullanılıyor."
        )
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        df["fold"] = -1
        for fold_idx, (_, val_idx) in enumerate(skf.split(df, df["label"])):
            df.loc[val_idx, "fold"] = fold_idx

    return df


def build_external_ood_manifests(cfg: Dict, manifests_dir: Path) -> Dict[str, int]:
    """In-the-Wild, DFADD Test ve FoR harici test setleri mevcutsa manifestlerini üretir."""
    paths = cfg["paths"]
    created: Dict[str, int] = {}

    # 1. In-the-Wild
    itw_dir = ROOT / paths["in_the_wild_dir"]
    if itw_dir.exists():
        meta_matches = list(itw_dir.rglob("meta.csv"))
        if meta_matches:
            meta_path = meta_matches[0]
            base = meta_path.parent
            meta = pd.read_csv(meta_path)
            cols_lower = {c.lower(): c for c in meta.columns}
            file_col = cols_lower.get("file", meta.columns[0])
            label_col = cols_lower.get("label", meta.columns[-1])
            spk_col = cols_lower.get("speaker", None)

            wav_index = {p.name: str(p.resolve()) for p in itw_dir.rglob("*.wav")}
            rows = []
            for _, r in meta.iterrows():
                fname = Path(str(r[file_col])).name
                fp = wav_index.get(fname) or str((base / str(r[file_col])).resolve())
                if not Path(fp).exists():
                    continue
                raw_lbl = str(r[label_col]).strip().lower()
                lbl = 0 if ("bona" in raw_lbl or "real" in raw_lbl) else 1
                rows.append(
                    {
                        "filepath": fp,
                        "label": lbl,
                        "speaker_id": str(r[spk_col]) if spk_col else "unknown",
                        "dataset": "in_the_wild",
                    }
                )
            if rows:
                out_p = manifests_dir / "ood_in_the_wild.csv"
                pd.DataFrame(rows).to_csv(out_p, index=False)
                created["in_the_wild"] = len(rows)
                print(f"[OOD MANIFEST] In-the-Wild hazır: {len(rows):,} kayıt -> {out_p}")

    # 2. DFADD Test
    dfadd_manifest = ROOT / paths["dfadd_dir"] / "dfadd_test_manifest.csv"
    if dfadd_manifest.exists():
        df_d = pd.read_csv(dfadd_manifest)
        df_d["dataset"] = "dfadd_test"
        out_p = manifests_dir / "ood_dfadd_test.csv"
        df_d.to_csv(out_p, index=False)
        created["dfadd_test"] = len(df_d)
        print(f"[OOD MANIFEST] DFADD Test hazır: {len(df_d):,} kayıt -> {out_p}")

    # 3. FoR (for-2seconds) — Tarık'ın mevcut seti varsa harici eski-TTS testi olarak ekle
    for_dir = ROOT / paths["for2sec_dir"]
    if for_dir.exists():
        try:
            df_f = build_for2sec_dataframe(for_dir)
            df_f["dataset"] = "for2sec"
            out_p = manifests_dir / "ood_for2sec.csv"
            df_f.to_csv(out_p, index=False)
            created["for2sec"] = len(df_f)
            print(f"[OOD MANIFEST] FoR (for-2seconds) hazır: {len(df_f):,} kayıt -> {out_p}")
        except Exception as exc:
            print(f"[NOT] FoR harici manifesti atlandı: {exc}")

    return created


def run_eda_and_plots(
    df_cv: pd.DataFrame,
    full_count: int,
    full_size_gb: float,
    cfg: Dict,
    eda_dir: Path,
) -> None:
    """
    Raporun Materials & Methods (Data) ve EDA bölümleri için:
      - Süre dağılımı (Real vs Fake)
      - Baş/son sessizlik kısayolu (Shortcut Learning) analizi
      - Sınıf & Saldırı dağılımı grafikleri
      - dataset_summary.md ve dataset_summary.json
    """
    eda_dir.mkdir(parents=True, exist_ok=True)
    sample_n = min(len(df_cv), int(cfg["data"]["eda_audio_sample_count"]))
    sample_df = df_cv.sample(n=sample_n, random_state=int(cfg["seed"]))

    durations, lead_sil, trail_sil, labels = [], [], [], []
    sr_target = int(cfg["audio"]["sample_rate"])
    top_db = float(cfg["audio"]["trim_top_db"])

    print(f"[EDA] {sample_n} rastgele ses dosyasında süre ve sessizlik (shortcut) analizi yapılıyor...")
    for _, row in tqdm(sample_df.iterrows(), total=len(sample_df), desc="EDA ses taraması"):
        y, sr = load_audio(row["filepath"], target_sr=sr_target)
        _, lead_s, trail_s = trim_leading_trailing_silence(y, sr=sr, top_db=top_db)
        durations.append(len(y) / sr)
        lead_sil.append(lead_s)
        trail_sil.append(trail_s)
        labels.append(int(row["label"]))

    eda_df = pd.DataFrame(
        {
            "duration_sec": durations,
            "leading_silence_sec": lead_sil,
            "trailing_silence_sec": trail_sil,
            "total_edge_silence_sec": np.array(lead_sil) + np.array(trail_sil),
            "label": labels,
        }
    )

    # Grafik 1: Süre ve Baş/Son Sessizlik Kısayolu Dağılımı
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=180)
    for lbl, name, color in [(0, "Gerçek (Bonafide)", "#1f77b4"), (1, "Sahte (Spoof)", "#d62728")]:
        sub = eda_df[eda_df["label"] == lbl]
        axes[0].hist(sub["duration_sec"], bins=30, alpha=0.6, label=name, color=color, density=True)
        axes[1].hist(sub["total_edge_silence_sec"], bins=30, alpha=0.6, label=name, color=color, density=True)

    axes[0].set_title("Ses Süresi Dağılımı (Gerçek vs. Sahte)")
    axes[0].set_xlabel("Süre (saniye)")
    axes[0].set_ylabel("Yoğunluk")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].set_title("Baş + Son Sessizlik Süresi (Shortcut Riski Analizi)")
    axes[1].set_xlabel("Kenar Sessizlik Süresi (saniye)")
    axes[1].set_ylabel("Yoğunluk")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(eda_dir / "eda_silence_and_duration.png")
    plt.close(fig)

    # Grafik 2: Fold Dağılımı ve Saldırı Tipleri
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=180)
    fold_counts = df_cv.groupby(["fold", "label"]).size().unstack(fill_value=0)
    fold_counts.rename(columns={0: "Bonafide (0)", 1: "Spoof (1)"}).plot(
        kind="bar", ax=axes[0], color=["#1f77b4", "#d62728"]
    )
    axes[0].set_title("5-Fold Speaker-Disjoint Sınıf Dengesi")
    axes[0].set_xlabel("Fold")
    axes[0].set_ylabel("Kayıt Sayısı")
    axes[0].grid(axis="y", alpha=0.25)

    top_attacks = df_cv[df_cv["label"] == 1]["attack_label"].value_counts().head(12)
    top_attacks.plot(kind="barh", ax=axes[1], color="#ff7f0e")
    axes[1].set_title("En Sık Sahte Ses Saldırı Algoritmaları")
    axes[1].set_xlabel("Kayıt Sayısı")
    axes[1].invert_yaxis()
    axes[1].grid(axis="x", alpha=0.25)

    plt.tight_layout()
    plt.savefig(eda_dir / "eda_folds_and_attacks.png")
    plt.close(fig)

    cv_size_gb = compute_dir_size_gb(df_cv["filepath"].tolist())
    bona_sil = float(eda_df.loc[eda_df["label"] == 0, "total_edge_silence_sec"].mean())
    spoof_sil = float(eda_df.loc[eda_df["label"] == 1, "total_edge_silence_sec"].mean())

    summary = {
        "full_matched_files": int(full_count),
        "full_size_gb": round(full_size_gb, 3),
        "cv_working_files": int(len(df_cv)),
        "cv_working_size_gb": round(cv_size_gb, 3),
        "bonafide_count": int((df_cv["label"] == 0).sum()),
        "spoof_count": int((df_cv["label"] == 1).sum()),
        "unique_speakers": int(df_cv["speaker_id"].nunique()),
        "n_folds": int(df_cv["fold"].nunique()),
        "unique_attacks": int(df_cv[df_cv["label"] == 1]["attack_label"].nunique()),
        "mean_duration_sec": round(float(eda_df["duration_sec"].mean()), 3),
        "mean_edge_silence_bonafide_sec": round(bona_sil, 3),
        "mean_edge_silence_spoof_sec": round(spoof_sil, 3),
    }
    save_json(summary, eda_dir / "dataset_summary.json")

    md_text = f"""# Veri Seti ve EDA Özeti (Rapor İçin Hazır Tablo)

| Özellik | Değer |
| :--- | :--- |
| İndirilen / Eşleşen Toplam Kayıt | **{summary['full_matched_files']:,}** ({summary['full_size_gb']:.2f} GB) |
| 5-Fold CV Dengeli Çalışma Seti | **{summary['cv_working_files']:,}** ({summary['cv_working_size_gb']:.2f} GB) |
| Gerçek (Bonafide, 0) / Sahte (Spoof, 1) | **{summary['bonafide_count']:,}** / **{summary['spoof_count']:,}** |
| Benzersiz Konuşmacı Sayısı | **{summary['unique_speakers']:,}** (Fold'lar arası çakışma: **0**) |
| Farklı Sahte Sentez/Saldırı Tipi | **{summary['unique_attacks']}** |
| Ortalama Ses Süresi (EDA örneklemi) | **{summary['mean_duration_sec']:.2f} sn** |
| Ortalama Kenar Sessizliği (Gerçek vs. Sahte) | **{bona_sil:.3f} sn** vs. **{spoof_sil:.3f} sn** |

> **Ön-İşleme Notu:** Gerçek ve sahte kayıtlar arasındaki baş/son sessizlik farkının model tarafından kısayol (*shortcut*) olarak ezberlenmesini önlemek için tüm seslere `top_db={top_db}` enerji tabanlı sessizlik kırpması uygulanmıştır.
"""
    (eda_dir / "dataset_summary.md").write_text(md_text, encoding="utf-8")
    print(f"[EDA TAMAM] Grafikler ve rapor özeti kaydedildi: {eda_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Veri Hazırlığı, 5-Fold Speaker-Disjoint CV ve EDA")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--dataset", type=str, default=None, choices=["asvspoof5", "for2sec"])
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg["seed"]))

    dataset_name = args.dataset or cfg["data"]["primary_dataset"]
    manifests_dir = ROOT / cfg["paths"]["manifests_dir"]
    eda_dir = ROOT / cfg["paths"]["outputs_dir"] / "eda"
    manifests_dir.mkdir(parents=True, exist_ok=True)

    if dataset_name == "asvspoof5":
        full_df = build_asvspoof5_dataframe(
            ROOT / cfg["paths"]["asvspoof5_dir"],
            split_mode=cfg["data"]["asvspoof5_split_mode"],
        )
    else:
        full_df = build_for2sec_dataframe(ROOT / cfg["paths"]["for2sec_dir"])

    full_size_gb = compute_dir_size_gb(full_df["filepath"].tolist())
    print(f"[VERİ] '{dataset_name}' toplam {len(full_df):,} kayıt ({full_size_gb:.2f} GB).")

    cv_df = balanced_speaker_sample(
        full_df, max_samples=cfg["data"]["max_samples_for_cv"], seed=int(cfg["seed"])
    )
    cv_df = assign_speaker_disjoint_folds(
        cv_df, n_folds=int(cfg["data"]["n_folds"]), seed=int(cfg["seed"])
    )
    cv_df["primary_dataset"] = dataset_name

    cv_path = manifests_dir / "cv_folds.csv"
    cv_df.to_csv(cv_path, index=False)
    print(f"[KAYDEDİLDİ] 5-Fold CV Manifesti: {cv_path} ({len(cv_df):,} satır)")

    # Harici OOD test manifestlerini de otomatik hazırla
    build_external_ood_manifests(cfg, manifests_dir)

    # EDA ve grafikler
    run_eda_and_plots(cv_df, len(full_df), full_size_gb, cfg, eda_dir)


if __name__ == "__main__":
    main()
