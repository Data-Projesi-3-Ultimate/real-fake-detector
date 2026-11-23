"""
Ses yükleme, ön-işleme (pre-processing) ve codec/kanal veri artırma araçları.

Tamamen NumPy, SciPy, soundfile ve librosa tabanlıdır; Windows ve Linux'ta
harici SoX/FFmpeg kurulumu gerektirmeden çalışır.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import librosa
import numpy as np
import soundfile as sf
from scipy import signal


def load_audio(path: str | Path, target_sr: int = 16000) -> Tuple[np.ndarray, int]:
    """
    Ses dosyasını (.flac, .wav vb.) 16 kHz mono float32 olarak okur.
    Önce hızlı soundfile dener, başarısız olursa librosa'ya düşer.
    """
    path = Path(path)
    try:
        y, sr = sf.read(str(path), dtype="float32", always_2d=False)
    except Exception:
        y, sr = librosa.load(str(path), sr=target_sr, mono=True)
        return y.astype(np.float32), target_sr

    if y.ndim > 1:
        y = np.mean(y, axis=1)

    y = np.asarray(y, dtype=np.float32)
    if y.size == 0:
        return np.zeros(target_sr, dtype=np.float32), target_sr

    if sr != target_sr:
        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr).astype(np.float32)

    # NaN / Inf güvenlik temizliği
    if not np.all(np.isfinite(y)):
        y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)

    return y, target_sr


def normalize_rms(y: np.ndarray, target_db: float = -20.0, eps: float = 1e-8) -> np.ndarray:
    """
    Ses yüksekliğini sabit bir RMS seviyesine (örn. -20 dBFS) normalize eder
    ve clipping önlemek için [-1.0, 1.0] aralığında sınırlar.
    """
    rms = float(np.sqrt(np.mean(y ** 2) + eps))
    if rms < 1e-6:
        return y.astype(np.float32)
    target_rms = 10.0 ** (target_db / 20.0)
    y_norm = y * (target_rms / rms)
    peak = float(np.max(np.abs(y_norm)) + eps)
    if peak > 0.99:
        y_norm = y_norm * (0.99 / peak)
    return y_norm.astype(np.float32)


def trim_leading_trailing_silence(
    y: np.ndarray, sr: int = 16000, top_db: float = 25.0, min_duration_sec: float = 0.25
) -> Tuple[np.ndarray, float, float]:
    """
    Başlangıç ve bitiş sessizliklerini enerji eşiği (top_db) ile kırpar.
    Dönüş: (kırpılmış_ses, baştaki_sessizlik_sn, sondaki_sessizlik_sn)

    Neden kritik?
    Audio deepfake veri setlerinde (özellikle FoR ve eski ASVspoof) modeller
    gerçek sentez izini değil dosya başı/sonu sessizlik süresini ezberleyebilir
    (shortcut learning).
    """
    total_len = len(y)
    if total_len == 0:
        return y, 0.0, 0.0

    y_trim, idx = librosa.effects.trim(y, top_db=top_db, frame_length=1024, hop_length=256)
    lead_sec = float(idx[0]) / sr
    trail_sec = float(max(0, total_len - idx[1])) / sr

    if len(y_trim) < int(min_duration_sec * sr):
        # Çok sessiz bir kayıtsa tamamen silmeyip orijinali koru
        return y.astype(np.float32), lead_sec, trail_sec

    return y_trim.astype(np.float32), lead_sec, trail_sec


def pad_or_crop(
    y: np.ndarray,
    target_len: int = 64000,
    random_crop: bool = True,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Sesi sabit pencere uzunluğuna (varsayılan 4.0 sn = 64.000 örnek) getirir.
    - Kısa ise: sıfır eklemek yerine tekrar (tile/repeat) ile doldurur
      (sıfır ekleme yapay sessizlik artefaktı yaratır!).
    - Uzun ise: eğitimde rastgele kırpma, testte merkezden kırpma yapar.
    """
    n = len(y)
    if n == 0:
        return np.zeros(target_len, dtype=np.float32)

    if n < target_len:
        reps = int(np.ceil(target_len / n))
        y_rep = np.tile(y, reps)
        return y_rep[:target_len].astype(np.float32)

    if n == target_len:
        return y.astype(np.float32)

    if random_crop:
        if rng is None:
            start = int(np.random.randint(0, n - target_len + 1))
        else:
            start = int(rng.integers(0, n - target_len + 1))
    else:
        start = (n - target_len) // 2

    return y[start : start + target_len].astype(np.float32)


def _mulaw_codec(y: np.ndarray, mu: int = 255, bits: int = 8) -> np.ndarray:
    """G.711 telefon hattı mu-law sıkıştırma + kuantizasyon simülasyonu."""
    y_clip = np.clip(y, -1.0, 1.0)
    encoded = np.sign(y_clip) * np.log1p(mu * np.abs(y_clip)) / np.log1p(mu)
    levels = (2 ** bits) - 1
    quantized = np.round((encoded + 1.0) * 0.5 * levels) / levels * 2.0 - 1.0
    decoded = np.sign(quantized) * (1.0 / mu) * ((1.0 + mu) ** np.abs(quantized) - 1.0)
    return decoded.astype(np.float32)


def _bandlimit_filter(
    y: np.ndarray, sr: int, low_hz: float, high_hz: float, order: int = 4
) -> np.ndarray:
    """Telefon (300-3400 Hz) veya VoIP/WhatsApp (80-6000 Hz) bant sınırlaması."""
    nyq = 0.5 * sr
    low = max(10.0, low_hz) / nyq
    high = min(nyq - 50.0, high_hz) / nyq
    if low >= high:
        return y
    sos = signal.butter(order, [low, high], btype="bandpass", output="sos")
    return signal.sosfilt(sos, y).astype(np.float32)


def _downsample_upsample(y: np.ndarray, sr: int, mid_sr: int = 8000) -> np.ndarray:
    """Düşük bit hızlı ağ/codec yeniden örnekleme artefaktı (16kHz -> 8kHz -> 16kHz)."""
    if mid_sr >= sr:
        return y
    y_low = librosa.resample(y, orig_sr=sr, target_sr=mid_sr)
    y_back = librosa.resample(y_low, orig_sr=mid_sr, target_sr=sr)
    if len(y_back) < len(y):
        y_back = np.pad(y_back, (0, len(y) - len(y_back)))
    return y_back[: len(y)].astype(np.float32)


def _add_noise_snr(
    y: np.ndarray, snr_db: float, rng: np.random.Generator, colored: bool = False
) -> np.ndarray:
    """Belirli SNR (dB) seviyesinde beyaz veya pembe/renkli ortam gürültüsü ekler."""
    noise = rng.standard_normal(len(y)).astype(np.float32)
    if colored:
        # Basit düşük geçiren filtre ile oda/ortam uğultusu benzeri renkli gürültü
        sos = signal.butter(2, 0.25, btype="low", output="sos")
        noise = signal.sosfilt(sos, noise).astype(np.float32)

    sig_power = float(np.mean(y ** 2) + 1e-8)
    noise_power = float(np.mean(noise ** 2) + 1e-8)
    target_noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    scaled_noise = noise * np.sqrt(target_noise_power / noise_power)
    return np.clip(y + scaled_noise, -1.0, 1.0).astype(np.float32)


def apply_codec_and_channel_augmentation(
    y: np.ndarray,
    sr: int = 16000,
    rng: Optional[np.random.Generator] = None,
    deterministic_profile: Optional[str] = None,
) -> np.ndarray:
    """
    Önerilen Codec-Aware modelin eğitiminde ve Sıkıştırılmış Gerçek Ses (FPR)
    stres testinde kullanılan gerçekçi kanal/codec bozulma boru hattı.

    deterministic_profile seçenekleri (stres testi için):
      - "telephony_g711": 300-3400 Hz bandpass + 8kHz resample + 8-bit mu-law
      - "voip_whatsapp": 100-5500 Hz bandpass + 7-bit mu-law + 18 dB ortam gürültüsü
      - "noisy_channel": 12 dB renkli ortam gürültüsü + hafif bant daraltma
      - None: Eğitim sırasında rastgele (stokastik) kombinasyon uygular.
    """
    if rng is None:
        rng = np.random.default_rng()

    out = y.copy()

    if deterministic_profile == "telephony_g711":
        out = _bandlimit_filter(out, sr, 300.0, 3400.0, order=4)
        out = _downsample_upsample(out, sr, mid_sr=8000)
        out = _mulaw_codec(out, mu=255, bits=8)
        return normalize_rms(out)

    if deterministic_profile == "voip_whatsapp":
        out = _bandlimit_filter(out, sr, 100.0, 5500.0, order=4)
        out = _mulaw_codec(out, mu=255, bits=7)
        out = _add_noise_snr(out, snr_db=18.0, rng=rng, colored=True)
        return normalize_rms(out)

    if deterministic_profile == "noisy_channel":
        out = _bandlimit_filter(out, sr, 80.0, 6500.0, order=3)
        out = _add_noise_snr(out, snr_db=12.0, rng=rng, colored=True)
        return normalize_rms(out)

    # Stokastik eğitim artırması (her adımda gerçekçi kombinasyonlar)
    # 1. Kanal bant sınırlaması (Telefon veya VoIP)
    if rng.random() < 0.6:
        if rng.random() < 0.5:
            out = _bandlimit_filter(out, sr, 300.0, float(rng.uniform(3200.0, 3800.0)))
        else:
            out = _bandlimit_filter(out, sr, 80.0, float(rng.uniform(4500.0, 6800.0)))

    # 2. Codec kuantizasyon / yeniden örnekleme
    choice = float(rng.random())
    if choice < 0.35:
        out = _mulaw_codec(out, mu=255, bits=int(rng.choice([7, 8])))
    elif choice < 0.65:
        out = _downsample_upsample(out, sr, mid_sr=int(rng.choice([8000, 12000])))

    # 3. Ortam gürültüsü (SNR 8 - 25 dB)
    if rng.random() < 0.6:
        snr = float(rng.uniform(8.0, 25.0))
        out = _add_noise_snr(out, snr_db=snr, rng=rng, colored=bool(rng.random() < 0.5))

    # 4. Hafif rastgele kazanç (gain)
    gain_db = float(rng.uniform(-4.0, 4.0))
    out = np.clip(out * (10.0 ** (gain_db / 20.0)), -1.0, 1.0)
    return out.astype(np.float32)


def preprocess_waveform(
    path: str | Path,
    target_sr: int = 16000,
    duration_sec: float = 4.0,
    rms_target_db: float = -20.0,
    trim_silence: bool = True,
    trim_top_db: float = 25.0,
    random_crop: bool = True,
    augment_codec: bool = False,
    codec_aug_prob: float = 0.6,
    deterministic_codec_profile: Optional[str] = None,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Tüm modellerin (Klasik ML, ResNet-18, WavLM Baseline, CA-WavLM-LoRA)
    birebir aynı adil ön-işlemeden geçmesini sağlayan standart boru hattı.
    """
    if rng is None:
        rng = np.random.default_rng()

    y, sr = load_audio(path, target_sr=target_sr)
    if trim_silence:
        y, _, _ = trim_leading_trailing_silence(y, sr=sr, top_db=trim_top_db)

    y = normalize_rms(y, target_db=rms_target_db)
    target_len = int(round(target_sr * duration_sec))
    y = pad_or_crop(y, target_len=target_len, random_crop=random_crop, rng=rng)

    if deterministic_codec_profile is not None:
        y = apply_codec_and_channel_augmentation(
            y, sr=sr, rng=rng, deterministic_profile=deterministic_codec_profile
        )
    elif augment_codec and (rng.random() < codec_aug_prob):
        y = apply_codec_and_channel_augmentation(y, sr=sr, rng=rng)

    return y.astype(np.float32)
