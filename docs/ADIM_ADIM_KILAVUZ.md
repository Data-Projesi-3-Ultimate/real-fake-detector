# Sıfırdan Başlayanlar İçin Adım Adım Çalıştırma Kılavuzu

Bu rehber, **daha önce hiç yapay zekâ modeli eğitmemiş** birinin bile 16 GB NVIDIA GPU'lu Windows (veya Linux) bilgisayarında projeyi baştan sona hatasız çalıştırabilmesi için hazırlanmıştır.

> **Ekip İş Bölümü Notu:**
> - **Kod ve doküman geliştirme:** Yusuf'un bilgisayarında düzenlenip `git push` edilir (buraya büyük veri indirilmez).
> - **Veri indirme ve model eğitimi:** 16 GB GPU'lu eğitim bilgisayarında (Tarık'ın Windows PC'si) `git pull` edilip aşağıdaki 8 adım sırasıyla çalıştırılır.

---

## ADIM 0: Eğitim Bilgisayarında Ortam Kurulumu (Tek Seferlik)

### 0.1. Python Sürümü (Çok Önemli!)
PyTorch CUDA paketleri Windows'ta en sorunsuz **Python 3.10 veya Python 3.11** ile çalışır. Python 3.13/3.14 kullanmayın!
- Windows PowerShell'de kontrol edin:
  ```powershell
  python --version
  ```
- Eğer 3.10 veya 3.11 değilse [python.org](https://www.python.org/downloads/release/python-3119/) üzerinden Python 3.11.9 kurun (kurulumda **"Add python.exe to PATH"** kutusunu işaretleyin).

### 0.2. Projeyi Çekin ve Sanal Ortam (venv) Kurun
```powershell
git clone <REPO_URL_VEYA_MEVCUT_KLASORE_GIT>
cd real-fake-detector
git pull

# Sanal ortam oluştur ve aktif et
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
*(Eğer PowerShell script çalıştırma izni hatası verirse önce `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` yazın.)*

### 0.3. PyTorch (CUDA GPU Destekli) ve Paketleri Kurun
```powershell
# 1. Önce ekran kartını (CUDA) gören PyTorch'u kurun:
pip install torch torchaudio torchvision --index-url https://download.pytorch.org/whl/cu124

# 2. Sonra projenin diğer tüm kütüphanelerini kurun:
pip install -r requirements.txt
```

### 0.4. Ekran Kartının Görüldüğünü Doğrulayın
```powershell
python -c "import torch; print('CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'YOK')"
```
Çıktıda **`CUDA: True | GPU: NVIDIA ...`** görmelisiniz. Eğer `False` çıkarsa NVIDIA ekran kartı sürücünüzü güncelleyin ve PyTorch CUDA kurulumunu tekrarlayın.

---

## ADIM 1: Veri Setlerini İndirme (~30 GB Önerilen Paket)

### Kaç GB Boş Yer Lazım?
- **Önerilen Paket (`--recommended`):**
  - ASVspoof 5 Protokol + Dev (`flac_D_aa..ac`): **~20 GB** (açıldığında ~22 GB)
  - In-the-Wild OOD Test: **~8.16 GB** (açıldığında ~10 GB)
  - DFADD Test Split: **~1.5 GB**
  - Arşivler açıldıktan sonra silinirse (`--delete-archives`) toplam **~35–40 GB** disk yeterlidir.
- **Eğer diskte 120+ GB boş yeriniz varsa**, ASVspoof 5'in `flac_T` (Train, +37.5 GB) setini de `--asvspoof5-train` ile ekleyip `config.yaml` içinde `asvspoof5_split_mode: "train_and_dev"` yapabilirsiniz.

### Komutu Çalıştırın
```powershell
python scripts/01_download_data.py --recommended --delete-archives
```
*(İnternet hızınıza göre 20–60 dakika sürebilir; kesilirse aynı komutu tekrar çalıştırın, Hugging Face kaldığı yerden devam eder.)*

> **İpucu — Beklemeden Hemen Deneme Yapmak İsterseniz:**
> Tarık'ın bilgisayarında zaten bulunan `for-2seconds` klasörünü `real-fake-detector/data/for-2seconds` içine kopyalayıp Adım 2'yi `--dataset for2sec` ile çalıştırarak tüm kodun çalıştığını 10 dakikada test edebilirsiniz. **Ancak asıl rapor sonuçlarını mutlaka ASVspoof 5 ile alın!**

---

## ADIM 2: Veri Temizliği, 5-Fold Bölme ve EDA Grafikleri

Bu adım veriyi tarar, gerçek/sahte dengesini %50–%50 kurar, **konuşmacı sızıntısı sıfır olacak şekilde 5-Fold bölmelerini** oluşturur ve rapora koyacağınız EDA grafiklerini üretir:

```powershell
python scripts/02_prepare_splits_and_eda.py
```

**Neler oluşur?**
- `manifests/cv_folds.csv` → 20.000 dengeli kaydın (10.000 gerçek + 10.000 sahte) 5-Fold tablosu
- `manifests/ood_in_the_wild.csv` ve `manifests/ood_dfadd_test.csv` → Harici test listeleri
- `outputs/eda/dataset_summary.md` → Hocanın *"number of data, size of data"* şartı için hazır tablo
- `outputs/eda/eda_silence_and_duration.png` → Gerçek vs. Sahte sessizlik kısayolu grafiği
- `outputs/eda/eda_folds_and_attacks.png` → 5-Fold dağılımı ve saldırı türleri grafiği

---

## ADIM 3: Yöntem 1 — Klasik Makine Öğrenmesi (k-NN, Random Forest, LightGBM)

172 boyutlu akustik özellikleri (`MFCC + Delta + Delta-Delta + LFCC + Spektral`) çıkarır ve 3 klasik modeli 5-Fold CV ile eğitir:

```powershell
python scripts/03_train_classical_ml.py --n-jobs 4
```
- **Tahmini süre:** CPU'da ~10–25 dakika (özellikler önbelleğe kaydedilir, tekrar çalıştırırsanız 2 dakika sürer).
- **Çıktı:** `outputs/results/classical_ml_results.json` ve `checkpoints/classical/`

---

## ADIM 4: Yöntem 2 — 2D Log-Mel Spektrogram + ResNet-18 (CNN)

`spek.py`'deki spektrogram fikrinin gerçek derin öğrenme uygulamasıdır. 16 GB GPU'da `fp16` ile 5 Fold eğitir:

```powershell
python scripts/04_train_cnn_spectrogram.py
```
- **Tahmini süre:** 16 GB GPU'da 5 Fold toplam ~30–60 dakika.
- **Kesilirse devam etme:** Örneğin Fold 2'de elektrik kesilirse `python scripts/04_train_cnn_spectrogram.py --folds 2 3 4` yazıp kaldığınız fold'dan devam edebilirsiniz!

---

## ADIM 5: Yöntem 3 (WavLM Baseline) & Yöntem 4 (Önerilen CA-WavLM-LoRA)

En kritik aşamadır. Önce standart dondurulmuş WavLM Baseline'ı, ardından bizim **literatür katkımız olan CA-WavLM-LoRA + Codec Artırma + Cross-Fold Temperature Kalibrasyonu** modelini 5 Fold eğitir:

```powershell
# Önce Yöntem 3 (Baseline — daha hızlıdır, ~45-75 dk):
python scripts/05_train_ssl_models.py --mode baseline

# Sonra Yöntem 4 (Önerilen Yenilik — ~2-3 saat):
python scripts/05_train_ssl_models.py --mode proposed
```

**Bellek (CUDA Out-of-Memory) hatası alırsanız ne yapmalısınız?**
`config.yaml` dosyasını açın ve `ssl:` altında şu iki satırı değiştirin:
```yaml
  batch_size: 8
  grad_accum_steps: 4
```
Bu değişiklik matematiksel olarak birebir aynı eğitimi (efektif batch = 32) yarı VRAM ile çalıştırır.

**Windows'ta `DataLoader worker` hatası alırsanız:**
`config.yaml` içinde `hardware:` altında `num_workers: 0` yapın.

---

## ADIM 6: Harici Çapraz Testler (OOD) ve Codec Stres Testi

Eğitilmiş tüm 6 modeli daha önce **hiç görmedikleri** `In-the-Wild`, `DFADD Test` (ve varsa `FoR`) veri setlerinde test eder; ayrıca gerçek insan seslerini **Telefon (G.711)**, **WhatsApp/VoIP** ve **Gürültülü Kanal** bozulmalarından geçirerek her modelin **yanlış alarm (Bonafide FPR)** oranını ölçer:

```powershell
python scripts/06_evaluate_cross_domain.py
```
- **Tahmini süre:** ~15–25 dakika.

---

## ADIM 7: Rapor Tablolarını ve Grafikleri Otomatik Üretme

Tüm deneyler bittiğinde tek komutla rapora doğrudan yapıştırılacak Markdown/LaTeX tablolarını ve yüksek çözünürlüklü (200 DPI) grafikleri üretir:

```powershell
python scripts/07_generate_report_assets.py
```

Çıktılar **`outputs/report_assets/`** klasöründe hazır bekler:
- `table1_5fold_cv_comparison.md` (ve `.tex`)
- `table2_cross_domain_ood.md`
- `table3_codec_stress_fpr.md`
- `fig1_roc_curves.png`
- `fig2_confusion_matrices.png`
- `fig3_calibration_reliability.png`
- `fig4_wavlm_layer_weights_xai.png`
- `fig5_codec_fpr_comparison.png`

---

## ADIM 8: Sonuçları Rapora İşleme ve Git'e Aktarma

1. `outputs/results/` ve `outputs/report_assets/` ve `outputs/eda/` dosyaları küçük metin/PNG dosyalarıdır; bunları git'e ekleyip Yusuf'la paylaşabilirsiniz (büyük `data/` ve `checkpoints/` `.gitignore` sayesinde otomatik hariç tutulur).
2. `docs/RAPOR_SABLONU.md` dosyasını açıp `[TABLO_1]`, `[DEĞER]` yerlerine `outputs/report_assets/` içindeki gerçek sayıları ve grafikleri yerleştirin.
3. Hocanın en önemli kuralını unutmayın:
   - **Results (Bulgular)** bölümünde **SADECE** tabloları ve rakamları verin, yorum yapmayın.
   - **Discussion (Tartışma)** bölümünde sonuçları `docs/LITERATUR_2024_2026.md` içindeki 2024–2026 makaleleriyle kıyaslayın ve literatür boşluğunu nasıl doldurduğumuzu anlatın.
