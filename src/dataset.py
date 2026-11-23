"""
PyTorch Dataset sınıfı (Windows ve Linux tam uyumlu).
Hem 2D Log-Mel Spektrogram (ResNet-18) hem Ham Dalga Formu (WavLM / CA-WavLM-LoRA)
modlarını destekler.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.audio_utils import preprocess_waveform
from src.features import extract_log_mel_spectrogram


class AudioDeepfakeDataset(Dataset):
    """
    Manifest DataFrame'inden ses okuyup ön-işleme yapan PyTorch Dataset.

    Beklenen sütunlar:
      - 'filepath': ses dosyasının yolu (.flac veya .wav)
      - 'label': 0 (bonafide / gerçek) veya 1 (spoof / sahte)
    """

    def __init__(
        self,
        df: pd.DataFrame,
        mode: str = "raw",  # "raw" (WavLM) veya "mel" (ResNet-18)
        sample_rate: int = 16000,
        duration_sec: float = 4.0,
        rms_target_db: float = -20.0,
        trim_silence: bool = True,
        trim_top_db: float = 25.0,
        is_train: bool = True,
        augment_codec: bool = False,
        codec_aug_prob: float = 0.6,
        deterministic_codec_profile: Optional[str] = None,
        n_mels: int = 128,
        n_fft: int = 1024,
        hop_length: int = 256,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if mode not in ("raw", "mel"):
            raise ValueError(f"Geçersiz mode: {mode}. 'raw' veya 'mel' olmalı.")

        self.df = df.reset_index(drop=True)
        self.mode = mode
        self.sample_rate = sample_rate
        self.duration_sec = duration_sec
        self.rms_target_db = rms_target_db
        self.trim_silence = trim_silence
        self.trim_top_db = trim_top_db
        self.is_train = is_train
        self.augment_codec = augment_codec and is_train
        self.codec_aug_prob = codec_aug_prob
        self.deterministic_codec_profile = deterministic_codec_profile
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.seed = seed

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        filepath = row["filepath"]
        label = float(row["label"])

        # Deterministik testlerde her örnek için sabit RNG kullan
        rng = None if self.is_train else np.random.default_rng(self.seed + idx)

        y = preprocess_waveform(
            path=filepath,
            target_sr=self.sample_rate,
            duration_sec=self.duration_sec,
            rms_target_db=self.rms_target_db,
            trim_silence=self.trim_silence,
            trim_top_db=self.trim_top_db,
            random_crop=self.is_train,
            augment_codec=self.augment_codec,
            codec_aug_prob=self.codec_aug_prob,
            deterministic_codec_profile=self.deterministic_codec_profile,
            rng=rng,
        )

        if self.mode == "mel":
            spec = extract_log_mel_spectrogram(
                y,
                sr=self.sample_rate,
                n_mels=self.n_mels,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
            )
            x = torch.from_numpy(spec)  # (1, n_mels, T)
        else:
            x = torch.from_numpy(y)     # (T_samples,)

        return x, torch.tensor(label, dtype=torch.float32)
