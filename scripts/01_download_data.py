"""
Adım 1: Veri Setlerini İndirme Scripti (Tarık'ın 16 GB GPU bilgisayarı için).

Kullanım örnekleri:
  # Önerilen paket (~30 GB toplam: ASVspoof 5 Dev + In-the-Wild + DFADD Test):
  python scripts/01_download_data.py --recommended

  # Sadece tek tek indirmek isterseniz:
  python scripts/01_download_data.py --asvspoof5-dev
  python scripts/01_download_data.py --asvspoof5-train   # Ekstra ~37.5 GB (opsiyonel)
  python scripts/01_download_data.py --in-the-wild       # ~8.16 GB (OOD Test 1)
  python scripts/01_download_data.py --dfadd-test        # ~3.760 örnek (OOD Test 2)
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import load_config


def check_disk_space(target_dir: Path, required_gb: float) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    _, _, free_bytes = shutil.disk_usage(target_dir)
    free_gb = free_bytes / (1024 ** 3)
    print(f"[DİSK] '{target_dir}' sürücüsünde boş alan: {free_gb:.1f} GB (Önerilen: >= {required_gb:.1f} GB)")
    if free_gb < required_gb:
        print(
            f"[UYARI] Boş disk alanı ({free_gb:.1f} GB), önerilen alandan ({required_gb:.1f} GB) az! "
            "İndirme sırasında disk dolabilir."
        )


def safe_extract_tar(tar_path: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"  -> Açılıyor: {tar_path.name} -> {dest_dir}")
    with tarfile.open(tar_path, "r:*") as tf:
        try:
            tf.extractall(path=dest_dir, filter="data")
        except TypeError:
            tf.extractall(path=dest_dir)


def download_hf_file(repo_id: str, filename: str, local_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download

    local_dir.mkdir(parents=True, exist_ok=True)
    print(f"[İNDİRİLİYOR] {repo_id} / {filename} ...")
    downloaded = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type="dataset",
        local_dir=str(local_dir),
    )
    return Path(downloaded)


def download_asvspoof5(asv_dir: Path, include_train: bool = False, delete_archives: bool = False) -> None:
    repo_id = "jungjee/asvspoof5"
    needed_gb = 115.0 if include_train else 45.0
    check_disk_space(asv_dir, required_gb=needed_gb)

    archive_dir = asv_dir / "archives"
    files = [
        "ASVspoof5_protocols.tar.gz",
        "flac_D_aa.tar",
        "flac_D_ab.tar",
        "flac_D_ac.tar",
    ]
    if include_train:
        files.extend(
            [
                "flac_T_aa.tar",
                "flac_T_ab.tar",
                "flac_T_ac.tar",
                "flac_T_ad.tar",
                "flac_T_ae.tar",
            ]
        )

    for fname in files:
        fpath = download_hf_file(repo_id, fname, archive_dir)
        safe_extract_tar(fpath, asv_dir)
        if delete_archives and fpath.exists():
            fpath.unlink()
            print(f"  -> Arşiv silindi (disk tasarrufu): {fpath.name}")

    print(f"[TAMAM] ASVspoof 5 hazır: {asv_dir}")


def download_in_the_wild(itw_dir: Path, delete_archives: bool = False) -> None:
    check_disk_space(itw_dir, required_gb=18.0)
    archive_dir = itw_dir / "archives"
    zip_path = download_hf_file("mueller91/In-The-Wild", "release_in_the_wild.zip", archive_dir)
    print(f"  -> ZIP açılıyor: {zip_path.name} -> {itw_dir}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(itw_dir)
    if delete_archives and zip_path.exists():
        zip_path.unlink()
    print(f"[TAMAM] In-the-Wild hazır: {itw_dir}")


def download_dfadd_test(dfadd_dir: Path) -> None:
    import pandas as pd
    import soundfile as sf
    from datasets import load_dataset
    from tqdm import tqdm

    check_disk_space(dfadd_dir, required_gb=5.0)
    out_audio_dir = dfadd_dir / "test_wav"
    out_audio_dir.mkdir(parents=True, exist_ok=True)

    print("[İNDİRİLİYOR] Hugging Face isjwdu/DFADD (test split)...")
    ds = load_dataset("isjwdu/DFADD", split="test")

    rows = []
    for idx, item in enumerate(tqdm(ds, desc="DFADD test dışa aktarılıyor")):
        audio = item["audio"]
        arr = audio["array"]
        sr = int(audio["sampling_rate"])
        raw_label = str(item.get("label", "")).strip().lower()
        name = str(item.get("audio_name", f"dfadd_test_{idx:06d}")).replace("/", "_")
        if not name.endswith(".wav"):
            name = Path(name).stem + ".wav"

        # Etiket standardı: 0 = bonafide/real, 1 = spoof/fake
        is_bonafide = any(tok in raw_label for tok in ("bona", "real", "human", "genuine")) or raw_label == "0"
        label = 0 if is_bonafide else 1

        wav_path = out_audio_dir / f"{idx:05d}_{name}"
        sf.write(str(wav_path), arr, sr)
        rows.append(
            {
                "filepath": str(wav_path.resolve()),
                "label": label,
                "raw_label": raw_label,
                "audio_name": name,
                "duration": float(item.get("audioduration", len(arr) / max(sr, 1))),
            }
        )

    manifest_path = dfadd_dir / "dfadd_test_manifest.csv"
    pd.DataFrame(rows).to_csv(manifest_path, index=False)
    print(f"[TAMAM] DFADD Test hazır ({len(rows)} kayıt): {manifest_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-Fake Audio Deepfake Veri Seti İndirici")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--recommended", action="store_true", help="ASVspoof5 Dev + In-the-Wild + DFADD Test indir")
    parser.add_argument("--asvspoof5-dev", action="store_true", help="ASVspoof 5 Protokol + Dev (~20 GB)")
    parser.add_argument("--asvspoof5-train", action="store_true", help="ASVspoof 5 Train ekle (+37.5 GB)")
    parser.add_argument("--in-the-wild", action="store_true", help="In-the-Wild OOD Test Seti (~8.16 GB)")
    parser.add_argument("--dfadd-test", action="store_true", help="DFADD Diffusion/Flow-Matching Test Seti")
    parser.add_argument("--delete-archives", action="store_true", help="Açıldıktan sonra .tar/.zip arşivlerini sil")
    args = parser.parse_args()

    cfg = load_config(args.config)
    paths = cfg["paths"]

    did_any = False
    if args.recommended or args.asvspoof5_dev or args.asvspoof5_train:
        download_asvspoof5(
            ROOT / paths["asvspoof5_dir"],
            include_train=args.asvspoof5_train,
            delete_archives=args.delete_archives,
        )
        did_any = True

    if args.recommended or args.in_the_wild:
        download_in_the_wild(ROOT / paths["in_the_wild_dir"], delete_archives=args.delete_archives)
        did_any = True

    if args.recommended or args.dfadd_test:
        download_dfadd_test(ROOT / paths["dfadd_dir"])
        did_any = True

    if not did_any:
        parser.print_help()
        print("\nİpucu: İlk başlangıç için şu komutu çalıştırın:")
        print("  python scripts/01_download_data.py --recommended")


if __name__ == "__main__":
    main()
