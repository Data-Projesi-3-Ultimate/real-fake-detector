import librosa
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Seslerin olduğu klasör ve PNG'lerin kaydedileceği klasör
SES_KLASORU = r"C:\Users\tarık\Desktop\data\for-2seconds" 
PNG_KLASORU = "./spektrogram_png"

Path(PNG_KLASORU).mkdir(parents=True, exist_ok=True)

# Klasördeki (alt klasörler dahil) ilk 10 .wav dosyasını bul
ilk_10_ses = list(Path(SES_KLASORU).rglob("*.wav"))[:10]

for i, wav_yolu in enumerate(ilk_10_ses, 1):
    # Sesi oku ve Mel-Spektrograma çevir
    y, sr = librosa.load(wav_yolu, sr=16000)
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    log_mel = librosa.power_to_db(mel, ref=np.max)
    
    # 0-1 arasına çek ve doğrudan PNG olarak kaydet
    norm = (log_mel - log_mel.min()) / (log_mel.max() - log_mel.min() + 1e-8)
    kayit_yolu = f"{PNG_KLASORU}/ornek_{i}_{wav_yolu.stem}.png"
    
    plt.imsave(kayit_yolu, norm, cmap='magma', origin='lower')
    print(f"Kaydedildi: {kayit_yolu}")