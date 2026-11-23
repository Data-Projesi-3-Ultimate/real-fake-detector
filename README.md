# Real vs. Fake Speech Deepfake Detector (CA-WavLM-LoRA)

Gerçek (*bonafide*) ve yapay zekâ üretimi (*spoof / deepfake*) insan seslerini ayırt etmek, telefon/VoIP sıkıştırması altında oluşan yanlış alarmları (Bonafide FPR) azaltmak ve olasılık kalibrasyonunu iyileştirmek amacıyla geliştirilmiş uçtan uca Veri Bilimi ve Derin Öğrenme projesidir.

> **Ekip İş Bölümü:** Kod/doküman geliştirme Git deposu üzerinden yürütülür; büyük veri setleri ve model ağırlıkları (`.gitignore` ile hariç tutulmuştur) yalnızca **16 GB NVIDIA GPU'lu eğitim bilgisayarında** indirilir ve eğitilir.

---

## 1. Ders / Akademik Rapor Şartları ve Proje Eşleşmesi

Proje mimarisi ve deney protokolü aşağıdaki akademik rapor gereksinimlerini **%100** karşılayacak şekilde kurgulanmıştır:

| Rapor / Değerlendirme Şartı | Bu Projedeki Karşılığı |
| :--- | :--- |
| **Abstract** | Genel problem, 4 paradigma (6 model), 5-Fold Speaker-Disjoint CV + OOD testleri ve temel bulguların özeti |
| **Introduction → Novelty (Özgün Katkı)** | **CA-WavLM-LoRA + Codec-Aware Eğitim + Cross-Fold Temperature Kalibrasyonu:** ASVspoof 5 (2026) sonrası raporlanan 2 büyük açığı — *sıkıştırılmış gerçek seste yanlış alarm (FPR)* ve *skor kalibrasyon hatası ($C_{\text{llr}}$ / ECE)* — tek bir hafif modelde çözer ve 13 WavLM katman ağırlığıyla **XAI (Açıklanabilir Yapay Zeka)** sunar. |
| **Literature Review (2024–2025–2026)** | Doğrulanmış güncel makaleler (ASVspoof 5 2024/2025/2026, DFADD 2024, CodecFake 2024, SpoofCeleb 2024–2025, MLAAD 2024–2026, LlamaPartialSpoof 2025) → [`docs/LITERATUR_2024_2026.md`](docs/LITERATUR_2024_2026.md) |
| **Materials & Methods → Data (Kaynak, Sayı, GB)** | Otomatik GB boyutu, kayıt sayısı, konuşmacı ve saldırı istatistikleri + EDA grafikleri (`scripts/02_prepare_splits_and_eda.py`) |
| **En Az 3 Farklı Yöntem Karşılaştırması** | **4 farklı paradigma (6 sınıflandırıcı):** `k-NN`, `Random Forest`, `LightGBM`, `2D ResNet-18`, `Frozen WavLM Baseline` ve `Önerilen CA-WavLM-LoRA` |
| **k-Fold Cross-Validation** | **5-Fold Speaker-Disjoint Stratified CV (`StratifiedGroupKFold`)** — Her fold %80 eğitim / %20 doğrulama; **konuşmacı çakışması = 0** |
| **Performans Metrikleri** | Zorunlu metrikler (**Accuracy, Precision, Recall, F1-Score / F-measure**) + ses adli bilişim standartları (**ROC-AUC, EER %, minDCF, ECE, $C_{\text{llr}}$, Bonafide FPR %**) |
| **Results (Yorumsuz) vs. Discussion (Karşılaştırma & Boşluk)** | Bulgular bölümünde yalnızca yorumsuz tablolar/grafikler; Tartışma bölümünde 2024–2026 literatürüyle kıyaslama ve doldurulan boşluk → [`docs/RAPOR_SABLONU.md`](docs/RAPOR_SABLONU.md) |

---

## 2. Veri Seti Bağlantıları, Boyutları (GB) ve Bölme Stratejisi

### Doğrulanmış Veri Seti Linkleri

| Veri Seti | Rol | Boyut & Kapsam | Doğrudan Bağlantı |
| :--- | :--- | :--- | :--- |
| **ASVspoof 5** *(Ana Eğitim & 5-Fold CV)* | Crowdsourced + 32 saldırı + adversarial + codec | Tamamı ~142 GB<br>Önerilen paket: `protocols` (20.7 MB) + `flac_D` (**~20 GB**)<br>*(Opsiyonel: `flac_T` +37.5 GB)* | Hugging Face: https://huggingface.co/datasets/jungjee/asvspoof5<br>Zenodo (`DOI: 10.5281/zenodo.14498691`): https://zenodo.org/records/14498691 |
| **In-the-Wild** *(Harici OOD Test 1)* | Gerçek YouTube/podcast ünlü & politikacı sesleri *(eğitimde ASLA kullanılmaz)* | **8.16 GB** (37.9 saat, 31.779 kayıt, 58 konuşmacı) | Hugging Face: https://huggingface.co/datasets/mueller91/In-The-Wild<br>Resmî Sayfa: https://deepfake-total.com/in_the_wild |
| **DFADD** *(Harici OOD Test 2)* | Yeni nesil Difüzyon & Flow-Matching TTS | Yalnızca `test` ayrımı: **~3.760 kayıt (~1.5 GB)** | Hugging Face: https://huggingface.co/datasets/isjwdu/DFADD |
| **FoR (Fake-or-Real)** *(Eski TTS Referansı)* | 2019 dönemi TTS/VC (`for-2seconds`) | Küçük (~1–2 GB) | York Univ.: https://bil.eecs.yorku.ca/datasets/ |

### Toplam Disk İhtiyacı ve Veri Bölme Oranı
- **Önerilen toplam indirme:** `~30 GB` (`ASVspoof 5 Dev + In-the-Wild + DFADD Test`). Arşivler açıldıktan sonra silinirse (`--delete-archives`) **`~35–40 GB` boş disk** yeterlidir.
- **Kaça bölüyoruz?**
  - Sınıf dengesizliğini gidermek ve 6 modeli × 5 Fold (30 model eğitimi) 16 GB GPU'da makul sürede eğitmek için ASVspoof 5 içinden konuşmacı ve saldırı çeşitliliği korunarak **20.000 dengeli kayıt (10.000 Gerçek + 10.000 Sahte)** seçilir (`config.yaml` üzerinden değiştirilebilir).
  - **5-Fold Speaker-Disjoint Stratified CV (`StratifiedGroupKFold`):** Her fold'da **16.000 Eğitim (%80) / 4.000 Doğrulama (%20)** kullanılır. Aynı konuşmacı (`SPEAKER_ID`) asla hem eğitimde hem doğrulamada yer almaz (sızıntı = `0`).
  - **Harici Test (Zero-Shot OOD):** Eğitimde hiç görülmemiş **In-the-Wild** ve **DFADD Test** setleri + **Telefon/WhatsApp/Gürültü Codec Stres Testi** ile gerçek dünya genellemesi ölçülür.

---

## 3. Ön-İşleme ve Karşılaştırılan 4 Yöntem (6 Sınıflandırıcı)

Tüm teknik ve matematiksel ayrıntılar için [`docs/ALGORITMA_VE_VERI_DETAYLARI.md`](docs/ALGORITMA_VE_VERI_DETAYLARI.md) dosyasına bakın.

### Standart Ses Ön-İşleme (`src/audio_utils.py`)
1. **16 kHz Mono `float32`** dönüşümü.
2. **Enerji Tabanlı Kenar Sessizliği Kırpma (`top_db=25`):** Modellerin dosya başı/sonu sessizlik süresini ezberlemesini (*shortcut learning*) engeller.
3. **RMS Ses Seviyesi Normalizasyonu (`-20 dBFS`)** ve peak koruma (`[-0.99, 0.99]`).
4. **Sabit 4.0 Saniye Pencereleme (`64.000 örnek`):** Kısa seslerde yapay sessizlik yaratmayan *repeat-padding*; uzun seslerde eğitimde rastgele, testte merkez kırpma.

### Karşılaştırılan 4 Paradigma (6 Sınıflandırıcı)
1. **Yöntem 1 — Klasik Makine Öğrenmesi (`scripts/03_train_classical_ml.py`):**
   - 172 boyutlu akustik/cepstral vektör (`20 MFCC + 20 Δ + 20 ΔΔ + 20 LFCC + 6 spektral özellik` ortalama/std) → **k-NN ($k=7$, kosinüs)**, **Random Forest (300 ağaç)** ve **LightGBM (500 ağaç)**.
2. **Yöntem 2 — 2D Spektrogram CNN (`scripts/04_train_cnn_spectrogram.py`):**
   - `spek.py` fikrinin kayıpsız tensor hâli: 128 bantlı normalize `Log-Mel Spektrogram` → **ResNet-18** (`AdamW`, `CosineAnnealingLR`, `fp16`).
3. **Yöntem 3 — Standart SSL Baseline (`scripts/05_train_ssl_models.py --mode baseline`):**
   - Dondurulmuş **WavLM-Base+** (yalnızca son katman) + `Mean/Std Pooling` + 2 katmanlı `MLP`.
4. **Yöntem 4 — ÖNERİLEN YENİLİK: CA-WavLM-LoRA (`scripts/05_train_ssl_models.py --mode proposed`):**
   - **13 Katmanlı Öğrenilebilir Füzyon** *(erken akustik/vocoder + üst fonetik katmanları birleştirir ve XAI katman önem grafiği üretir)*,
   - **PEFT LoRA ($r=8, \alpha=16$)** *(yalnızca ~%1–2 eğitilebilir parametre ile 16 GB GPU'da hızlı ve kararlı ince ayar)*,
   - **Attentive Statistics Pooling (ASP)** *(sahte iz taşıyan zaman çerçevelerine odaklanır)*,
   - **Simetrik Codec/Telefon/VoIP Veri Artırması + Label-Smoothed BCE** *(sıkıştırılmış gerçek seslerde yanlış alarmı düşürür)*,
   - **Sızıntısız Cross-Fold Post-Hoc Temperature Scaling** *($C_{\text{llr}}$ ve ECE kalibrasyon hatasını düşürür)*.

---

## 4. Sıfırdan Adım Adım Çalıştırma Rehberi (16 GB GPU Eğitim Bilgisayarı)

Daha detaylı açıklamalar ve sorun giderme ipuçları için [`docs/ADIM_ADIM_KILAVUZ.md`](docs/ADIM_ADIM_KILAVUZ.md) dosyasına da bakabilirsiniz.

### Adım 0: Ortam Kurulumu (Windows + NVIDIA GPU)
> **Önemli:** Windows'ta PyTorch CUDA paketleri için **Python 3.10 veya Python 3.11** kullanın (Python 3.13/3.14 kullanmayın).

```powershell
# 1. Depoyu çekin ve sanal ortam oluşturun
cd real-fake-detector
git pull
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Önce CUDA destekli PyTorch'u kurun
pip install torch torchaudio torchvision --index-url https://download.pytorch.org/whl/cu124

# 3. Diğer bağımlılıkları kurun
pip install -r requirements.txt

# 4. Ekran kartının (CUDA) göründüğünü doğrulayın
python -c "import torch; print('CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'YOK')"
```

### Adım 1: Veri Setlerini İndirin (~30 GB Önerilen Paket)
```powershell
python scripts/01_download_data.py --recommended --delete-archives
```
*(İndirme kesilirse aynı komutu tekrar çalıştırın, kaldığı yerden devam eder. Sadece hızlı kod testi yapmak isterseniz mevcut `for-2seconds` klasörünüzü `data/for-2seconds` altına koyup Adım 2'yi `--dataset for2sec` ile deneyebilirsiniz; ancak final rapor sonuçlarını mutlaka ASVspoof 5 ile alın.)*

### Adım 2: Veri Temizliği, 5-Fold Bölme ve EDA Grafikleri
```powershell
python scripts/02_prepare_splits_and_eda.py
```
- **Üretilenler:** `manifests/cv_folds.csv`, harici OOD manifestleri, `outputs/eda/dataset_summary.md` ve EDA grafikleri (`eda_silence_and_duration.png`, `eda_folds_and_attacks.png`).

### Adım 3: Yöntem 1 — Klasik ML (k-NN, Random Forest, LightGBM)
```powershell
python scripts/03_train_classical_ml.py --n-jobs 4
```
- **Tahmini süre:** ~10–25 dk (172 akustik özellik önbelleğe alınır).

### Adım 4: Yöntem 2 — 2D Log-Mel Spektrogram + ResNet-18
```powershell
python scripts/04_train_cnn_spectrogram.py
```
- **Tahmini süre:** 16 GB GPU'da ~30–60 dk. *(Kesilirse `--folds 2 3 4` ile kaldığınız fold'dan devam edebilirsiniz.)*

### Adım 5: Yöntem 3 (WavLM Baseline) & Yöntem 4 (Önerilen CA-WavLM-LoRA + Kalibrasyon)
```powershell
# Yöntem 3 — Baseline (~45-75 dk)
python scripts/05_train_ssl_models.py --mode baseline

# Yöntem 4 — Önerilen Yenilik + Kalibrasyon + Katman XAI (~2-3 saat)
python scripts/05_train_ssl_models.py --mode proposed
```
> **OOM (Bellek) veya Windows Worker Hatası Olursa:** `config.yaml` içinde `ssl.batch_size: 8`, `ssl.grad_accum_steps: 4` (efektif batch=32 korunur) ve gerekirse `hardware.num_workers: 0` yapın.

### Adım 6: Çapraz Veri Seti (OOD) ve Codec Stres Testi
```powershell
python scripts/06_evaluate_cross_domain.py
```
- Tüm 6 modeli eğitimde hiç görmedikleri **In-the-Wild**, **DFADD Test** (ve varsa **FoR**) setlerinde ölçer; ayrıca **Fold-0** doğrulama gerçek seslerini **Telefon (G.711)**, **WhatsApp/VoIP** ve **Gürültülü Kanal** bozulmalarından geçirerek sızıntısız **Bonafide FPR (%)** stres testini çalıştırır.

### Adım 7: Rapor Tablolarını ve Grafikleri Otomatik Üretin
```powershell
python scripts/07_generate_report_assets.py
```
**`outputs/report_assets/`** altında rapora doğrudan yapıştırılacak tüm çıktılar oluşur:
- `table1_5fold_cv_comparison.md` ve `.tex` (5-Fold Mean ± Std karşılaştırma tablosu)
- `table2_cross_domain_ood.md` (In-the-Wild & DFADD Zero-Shot OOD tablosu)
- `table3_codec_stress_fpr.md` (Sıkıştırılmış gerçek seste yanlış alarm FPR tablosu)
- `fig1_roc_curves.png` (Tüm modellerin ROC eğrileri)
- `fig2_confusion_matrices.png` (Ana paradigmaların Confusion Matrix'leri)
- `fig3_calibration_reliability.png` (Temperature Scaling Öncesi vs. Sonrası Güvenilirlik Diyagramı)
- `fig4_wavlm_layer_weights_xai.png` (13 WavLM katmanı önem ağırlıkları — XAI)
- `fig5_codec_fpr_comparison.png` (Telefon/WhatsApp/Gürültü altında FPR karşılaştırması)

### Adım 8: Raporu Tamamlayın
1. [`docs/RAPOR_SABLONU.md`](docs/RAPOR_SABLONU.md) dosyasını açıp `[DEĞER]` ve `[TABLO]` yerlerini `outputs/eda/` ile `outputs/report_assets/` çıktılarınızla doldurun.
2. **Kritik Kural:** `4. Results` bölümüne **hiçbir yorum eklemeyin**; tüm yorumları, 2024–2026 makaleleriyle karşılaştırmaları ve literatür boşluğunu nasıl doldurduğumuzu `5. Discussion` bölümünde yazın.

---

## 5. Proje Klasör Yapısı

```text
real-fake-detector/
├── README.md                             # Bu dosya (Genel bakış + adım adım çalışma rehberi)
├── config.yaml                           # Veri yolları, 5-fold, ön-işleme ve hiperparametre ayarları
├── requirements.txt                      # Python bağımlılıkları
├── spek.py                               # İlk spektrogram prototipi
├── docs/
│   ├── ADIM_ADIM_KILAVUZ.md              # Ayrıntılı kurulum, süre tahmini ve hata giderme kılavuzu
│   ├── ALGORITMA_VE_VERI_DETAYLARI.md    # Ön-işleme, 6 modelin matematiği ve metrik formülleri
│   ├── LITERATUR_2024_2026.md            # Doğrulanmış 2024–2026 makale özetleri ve boşluk analizi
│   └── RAPOR_SABLONU.md                  # Hocanın tahtadaki kurallarına %100 uyumlu rapor şablonu
├── src/
│   ├── audio_utils.py                    # 16 kHz mono, sessizlik kırpma, RMS norm, codec artırma
│   ├── features.py                       # 172 akustik/cepstral özellik & 2D Log-Mel çıkarıcı
│   ├── metrics.py                        # Acc/Prec/Rec/F1/AUC/EER/minDCF/ECE/C_llr + TemperatureScaler
│   ├── dataset.py                        # PyTorch Dataset (Windows/Linux uyumlu)
│   ├── utils.py                          # Seed, config, cihaz, fold özetleme yardımcıları
│   └── models/
│       ├── cnn_resnet.py                 # Yöntem 2: 2D Log-Mel ResNet-18
│       ├── ssl_baseline.py               # Yöntem 3: Frozen WavLM-Base+ + MLP
│       └── proposed_ca_wavlm_lora.py     # Yöntem 4: Önerilen CA-WavLM-LoRA (Multi-Layer + ASP)
└── scripts/
    ├── 01_download_data.py               # Veri indirici
    ├── 02_prepare_splits_and_eda.py      # 5-Fold Speaker-Disjoint bölme + EDA
    ├── 03_train_classical_ml.py          # Yöntem 1: k-NN, Random Forest, LightGBM
    ├── 04_train_cnn_spectrogram.py       # Yöntem 2: ResNet-18
    ├── 05_train_ssl_models.py            # Yöntem 3 & 4: WavLM Baseline + CA-WavLM-LoRA + Kalibrasyon
    ├── 06_evaluate_cross_domain.py       # Zero-Shot OOD + Codec Stres Testi (FPR)
    └── 07_generate_report_assets.py      # Rapor tabloları (.md/.tex) ve 5 grafik (.png)
```
