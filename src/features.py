"""
Özellik çıkarım (Feature Extraction) modülü:
1) Klasik Makine Öğrenmesi için 172 boyutlu akustik + cepstral vektör:
   - 20 MFCC + 20 Delta + 20 Delta-Delta (mean & std -> 120 özellik)
   - 20 LFCC (Linear Frequency Cepstral Coefficients, mean & std -> 40 özellik)
     * Not: LFCC yüksek frekanslardaki vocoder izlerini yakalamada MFCC'den daha
       etkilidir ve ASVspoof literatüründe standarttır.
   - 6 Spektral/Zamansal özellik: Spectral Centroid, Bandwidth, Rolloff, Flatness,
     Zero-Crossing Rate, RMS Energy (mean & std -> 12 özellik)
2) 2D CNN (ResNet-18) için normalize Log-Mel Spektrogram (1, n_mels, T).
"""

from __future__ import annotations

import librosa
import numpy as np
from scipy.fftpack import dct


def _linear_filterbank(sr: int, n_fft: int, n_filters: int = 20) -> np.ndarray:
    """LFCC hesabı için doğrusal (linear) aralıklı üçgen filtre bankası oluşturur."""
    n_freqs = n_fft // 2 + 1
    freqs = np.linspace(0.0, sr / 2.0, n_freqs)
    edges = np.linspace(0.0, sr / 2.0, n_filters + 2)
    fb = np.zeros((n_filters, n_freqs), dtype=np.float32)
    for i in range(n_filters):
        left, center, right = edges[i], edges[i + 1], edges[i + 2]
        up = (freqs - left) / max(center - left, 1e-8)
        down = (right - freqs) / max(right - center, 1e-8)
        fb[i] = np.maximum(0.0, np.minimum(up, down))
    return fb


def extract_lfcc(
    y: np.ndarray,
    sr: int = 16000,
    n_fft: int = 1024,
    hop_length: int = 256,
    n_filters: int = 40,
    n_lfcc: int = 20,
) -> np.ndarray:
    """Linear Frequency Cepstral Coefficients (LFCC) hesaplar -> shape (n_lfcc, T)."""
    stft_mag = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length)) ** 2
    fb = _linear_filterbank(sr=sr, n_fft=n_fft, n_filters=n_filters)
    linear_spec = np.dot(fb, stft_mag)
    log_spec = np.log(np.maximum(linear_spec, 1e-10))
    lfcc = dct(log_spec, type=2, axis=0, norm="ortho")[:n_lfcc]
    return lfcc.astype(np.float32)


def extract_handcrafted_features(
    y: np.ndarray, sr: int = 16000, n_fft: int = 1024, hop_length: int = 256
) -> np.ndarray:
    """
    Klasik ML modelleri (k-NN, Random Forest, LightGBM) için 172 boyutlu özellik vektörü.
    """
    mfcc = librosa.feature.mfcc(
        y=y, sr=sr, n_mfcc=20, n_fft=n_fft, hop_length=hop_length
    )
    delta1 = librosa.feature.delta(mfcc, order=1)
    delta2 = librosa.feature.delta(mfcc, order=2)
    lfcc = extract_lfcc(y, sr=sr, n_fft=n_fft, hop_length=hop_length, n_lfcc=20)

    centroid = librosa.feature.spectral_centroid(
        y=y, sr=sr, n_fft=n_fft, hop_length=hop_length
    )
    bandwidth = librosa.feature.spectral_bandwidth(
        y=y, sr=sr, n_fft=n_fft, hop_length=hop_length
    )
    rolloff = librosa.feature.spectral_rolloff(
        y=y, sr=sr, n_fft=n_fft, hop_length=hop_length
    )
    flatness = librosa.feature.spectral_flatness(
        y=y, n_fft=n_fft, hop_length=hop_length
    )
    zcr = librosa.feature.zero_crossing_rate(y=y, frame_length=n_fft, hop_length=hop_length)
    rms = librosa.feature.rms(y=y, frame_length=n_fft, hop_length=hop_length)

    blocks = [mfcc, delta1, delta2, lfcc, centroid, bandwidth, rolloff, flatness, zcr, rms]
    stats = []
    for mat in blocks:
        stats.append(np.mean(mat, axis=1))
        stats.append(np.std(mat, axis=1))

    feat = np.concatenate(stats, axis=0).astype(np.float32)
    feat = np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)
    return feat


def get_handcrafted_feature_names() -> list[str]:
    """Özellik önem sıralaması (LightGBM / RF feature importance) için 172 sütun adı."""
    names: list[str] = []
    for prefix, count in [("mfcc", 20), ("delta1", 20), ("delta2", 20), ("lfcc", 20)]:
        for stat in ("mean", "std"):
            for i in range(count):
                names.append(f"{prefix}_{i:02d}_{stat}")
    for spec_name in ("centroid", "bandwidth", "rolloff", "flatness", "zcr", "rms"):
        names.append(f"{spec_name}_mean")
        names.append(f"{spec_name}_std")
    return names


def extract_log_mel_spectrogram(
    y: np.ndarray,
    sr: int = 16000,
    n_mels: int = 128,
    n_fft: int = 1024,
    hop_length: int = 256,
) -> np.ndarray:
    """
    2D CNN (ResNet-18) için (1, n_mels, T) boyutunda z-score normalize Log-Mel Spektrogram.
    spek.py'deki PNG kaydetme fikrinin kayıpsız ve 10x hızlı tensor karşılığıdır.
    """
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_mels=n_mels, n_fft=n_fft, hop_length=hop_length, power=2.0
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)
    mean = float(np.mean(log_mel))
    std = float(np.std(log_mel) + 1e-6)
    norm = (log_mel - mean) / std
    return norm[np.newaxis, :, :].astype(np.float32)
