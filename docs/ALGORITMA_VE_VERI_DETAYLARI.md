# Veri Stratejisi, Ön-İşleme ve Algoritmaların En İnce Detayına Kadar Rehberi

Bu doküman, projenin **Materials & Methods** bölümünün teknik omurgasını oluşturur. Hem ekip içinde neyin neden yapıldığını anlamanız hem de hocanın sorularına bilimsel gerekçeyle cevap verebilmeniz için yazılmıştır.

---

## 1. Veri Seti Seçimi, Boyutları (GB) ve Kaça Bölüneceği

### 1.1. Neden Sadece FoR (2019) Kullanmıyoruz?
- **FoR (`for-2seconds`)** 2019 yılına ait eski TTS/VC modellerini içerir ve stüdyo kalitesinde temizdir. 2026 yılında yalnızca FoR üzerinde %99 başarı almak bilimsel olarak geçersiz sayılır çünkü modeller gerçek dünyadaki gürültülü seslerde ve modern difüzyon/codec ses klonlarında çöker.
- Bu nedenle **ASVspoof 5 (2024/2025)** ana eğitim/doğrulama setimiz, **In-the-Wild** ve **DFADD** harici (*zero-shot*) gerçekçilik testlerimiz, **FoR** ise yalnızca eski nesil TTS karşılaştırma referansımızdır.

### 1.2. Veri Seti Boyutları ve Seçilen Paket
| Veri Seti | Orijinal Tam Boyut | Projede Kullanılan Bölüm | Kayıt Sayısı | Rolü |
| :--- | :--- | :--- | :--- | :--- |
| **ASVspoof 5** | ~142 GB (~2.000 konuşmacı, 32 saldırı) | `ASVspoof5_protocols` (20.7 MB) + `flac_D` (~20 GB) *(opsiyonel +`flac_T` 37.5 GB)* | Eşleşen ~140k kayıttan **dengeli 20.000 çalışma seti** (10.000 Gerçek + 10.000 Sahte) | **5-Fold Speaker-Disjoint CV** (Ana eğitim & doğrulama) |
| **In-the-Wild** | 8.16 GB (37.9 saat) | Tüm set veya dengeli 4.000 kayıt | 31.779 kayıt (58 ünlü/politikacı) | **Harici OOD Test 1** (Gerçek YouTube/Sosyal Medya) |
| **DFADD** | ~208.000 satır | `test` ayrımı (~1.5 GB) | ~3.760 kayıt (Difüzyon & Flow-Matching) | **Harici OOD Test 2** (Yeni Nesil Sentez) |
| **FoR (`for-2seconds`)** | Küçük (~1–2 GB) | Mevcut klasör (opsiyonel) | ~17.800 kayıt | **Harici Test 3** (Eski TTS referansı) |

> **Hocanız "Neden 142 GB'ın tamamını değil de dengeli 20.000 örnekle 5-Fold CV yaptınız?" diye sorarsa verilecek bilimsel cevap:**
> 1. ASVspoof 5 ham hâlinde ağır sınıf dengesizliğine sahiptir (sahte örnek sayısı gerçek örnek sayısının birkaç katıdır). Sınıf dengesizliği `Accuracy` ve `Precision` metriklerini yanıltır; bu yüzden konuşmacı ve saldırı çeşitliliğini koruyan **%50 Gerçek / %50 Sahte tabakalı alt-örnekleme (stratified balanced sampling)** uygulanmıştır.
> 2. 6 farklı sınıflandırıcıyı **5-Fold Çapraz Doğrulama (toplam 30 model eğitimi)** ile adil kıyaslayabilmek ve tek 16 GB GPU bütçesinde tekrarlanabilir (*reproducible*) deney yürütmek için 20.000 kayıt (her fold'da 16.000 eğitim / 4.000 doğrulama) istatistiksel güç ve hesaplama verimliliği açısından optimum noktadır.

### 1.3. Veri Bölme Stratejisi (Data Splitting & Zero Leakage)
Ses verisinde **rastgele %80 / %20 bölme YAPILMAZ!** Eğer aynı konuşmacının (örneğin `D_0042`) 3 kaydı eğitimde, 2 kaydı testte olursa model sahteciliği değil **kişinin ses tonunu** ezberler (*speaker data leakage*).

Bizim uyguladığımız 2 aşamalı protokol:
1. **İç Doğrulama (Internal Validation) — 5-Fold Speaker-Disjoint Stratified Cross-Validation (`StratifiedGroupKFold(n_splits=5)`):**
   - Veriyi **konuşmacı kimliğine (`SPEAKER_ID`) göre gruplayarak** 5 eşit parçaya böleriz.
   - Her adımda **4 Fold (%80 = ~16.000 kayıt) Eğitim**, kalan **1 Fold (%20 = ~4.000 kayıt) Doğrulama** olur.
   - Her 5 fold için **Train ∩ Val konuşmacı çakışması = 0** olduğu kod tarafından `assert` ile doğrulanır.
   - Tüm 6 model **birebir aynı `manifests/cv_folds.csv`** bölmelerinde değerlendirilir ve sonuçlar **Ortalama ± Standart Sapma** olarak raporlanır.
2. **Dış Test (External Zero-Shot OOD Test):**
   - Eğitimde **hiç görülmemiş** bambaşka veri setleri (**In-the-Wild** ve **DFADD Test**) ve **Telefon/VoIP Sıkıştırma Stres Testi** ile gerçek dünya genellemesi ölçülür.

---

## 2. Ses Ön-İşleme (Pre-processing) Algoritmaları — Adım Adım

Tüm modellerin aynı adil temelden başlaması için `src/audio_utils.py` içinde sırasıyla şu 5 algoritma çalışır:

1. **Örnekleme Hızı ve Kanal Standardizasyonu (`16 kHz, Mono, float32`):**
   - Farklı mikrofon ve veri setlerinden gelen sesler (22.05 kHz, 24 kHz, 44.1 kHz, stereo vb.) tek standarda (16.000 Hz, tek kanal) indirilir. `WavLM` gibi modeller doğrudan 16 kHz bekler.
2. **Enerji Tabanlı Kenar Sessizliği Kırpma (`librosa.effects.trim`, `top_db=25`):**
   - **Neden?** Ses deepfake literatüründe en ünlü tuzak **sessizlik kısayoludur (*silence shortcut*)**. Bazı TTS modelleri kaydın başında/sonunda sıfır sessizlik bırakırken gerçek mikrofon kayıtlarında ortam uğultusu olur. Baş/son sessizliği kırparak modelin hile yapmasını engelliyoruz (ve EDA aşamasında bu farkı grafikle belgeliyoruz).
3. **RMS Ses Seviyesi Normalizasyonu (`-20 dBFS` + Peak Limiter `[-0.99, 0.99]`):**
   - Ses yüksekliği farklarının (örn. TTS'lerin hep yüksek sesli çıkması) sınıflandırmayı etkilemesini önler.
4. **Sabit Pencereleme (`4.0 saniye = 64.000 örnek`) — Tekrarlı Doldurma (*Tile/Repeat Padding*):**
   - **4 saniyeden uzun kayıtlar:** Eğitimde rastgele 4 saniyelik kırpma (*random crop* — doğal veri artırma sağlar), doğrulama/testte deterministik merkez kırpma (*center crop*).
   - **4 saniyeden kısa kayıtlar:** Sıfır eklemek (*zero-padding*) yerine sesin kendini tekrar ederek doldururuz (*repeat padding*); çünkü sona sıfır eklemek yapay sessizlik artefaktı yaratır.
5. **Codec ve Kanal Bozulma Artırması (Yalnızca Önerilen Yöntem 4 Eğitiminde ve Stres Testinde):**
   - **Bant Sınırlama (Butterworth Bandpass):** Telefon (300–3400 Hz) veya VoIP/WhatsApp (80–6500 Hz) spektral kesimi.
   - **G.711 $\mu$-law Kuantizasyon:** 7–8 bit logaritmik sıkıştırma artefaktı.
   - **Yeniden Örnekleme Bozulması:** 16 kHz → 8/12 kHz → 16 kHz düşük bit-hızı simülasyonu.
   - **Ortam Gürültüsü (SNR 8–25 dB):** Beyaz ve alçak geçiren filtreli renkli oda gürültüsü.
   - **Amaç:** Bu bozulmalar hem gerçek hem sahte seslere simetrik uygulandığında model *"düşük kalite/sıkıştırma = sahte ses"* yanılgısından kurtulur.

---

## 3. Karşılaştırılan 4 Farklı Yöntem (6 Sınıflandırıcı) ve Algoritmaları

### Yöntem 1: Klasik Makine Öğrenmesi (`src/features.py` + `scripts/03_train_classical_ml.py`)
Sesten **172 boyutlu fiziksel/akustik özellik vektörü** çıkarılır:
- **20 MFCC + 20 Birinci Türev ($\Delta$) + 20 İkinci Türev ($\Delta\Delta$)** (ortalama & std → 120 özellik): İnsan işitme eğrisine göre ses tınısı ve zamansal değişimi.
- **20 LFCC (Linear Frequency Cepstral Coefficients)** (ortalama & std → 40 özellik): MFCC'nin aksine **yüksek frekanslarda (4–8 kHz)** yüksek çözünürlük sunar; yapay vocoder izlerini yakalamada ASVspoof literatüründe standarttır.
- **6 Spektral/Zamansal Özet** (`Spectral Centroid`, `Bandwidth`, `Rolloff`, `Flatness`, `Zero-Crossing Rate`, `RMS`; ortalama & std → 12 özellik).

Bu 172 özellik `StandardScaler` ile ölçeklenip **3 farklı klasik sınıflandırıcı** ile eğitilir:
1. **k-NN (`KNeighborsClassifier`, $k=7$, kosinüs mesafesi, mesafe ağırlıklı):** Parametrik olmayan komşuluk tabanlı taban model.
2. **Random Forest (`300 ağaç`):** Paralel karar ağacı topluluğu (*bagging*), doğrusal olmayan özellik etkileşimlerini yakalar.
3. **LightGBM (`500 ağaç`, `lr=0.05`):** Gradyan artırmalı karar ağaçları (*gradient boosting*), tablosal akustik özelliklerde en güçlü klasik yöntemdir ve hangi frekans/cepstral özelliklerin önemli olduğunu (*feature importance*) raporlar.

---

### Yöntem 2: 2D Log-Mel Spektrogram + ResNet-18 (`src/models/cnn_resnet.py` + `scripts/04_train_cnn_spectrogram.py`)
- Ses 128 Mel bandı (`n_fft=1024`, `hop_length=256`) ile 2 boyutlu zaman-frekans haritasına (`1 × 128 × 251`) dönüştürülüp z-score normalize edilir (`spek.py`'nin kayıpsız tensor hâli).
- **ResNet-18 (Residual Convolutional Neural Network):** ImageNet ön-eğitimli ağırlıklarla başlar (ilk RGB evrişim katmanı kanal ortalaması alınarak 1 kanala uyarlanır).
- **Optimizasyon:** `AdamW` (`lr=3e-4`), `CosineAnnealingLR`, `BCEWithLogitsLoss`, `fp16` otomatik karma hassasiyet (*AMP*) ve erken durdurma (*Early Stopping*).

---

### Yöntem 3: Standart Ön-Eğitimli SSL Baseline — Frozen WavLM-Base+ (`src/models/ssl_baseline.py`)
- **WavLM-Base+** (`microsoft/wavlm-base-plus`, 94M parametre): 94.000 saatlik konuşma verisi üzerinde kendi kendine denetimli (*Self-Supervised Learning*) olarak eğitilmiş Transformer ses modelidir.
- **Standart yaklaşım:** Tüm WavLM ağırlıkları dondurulur (*frozen*), yalnızca **son katmandan (Layer 12)** çıkan çerçeve temsillerinin zaman ekseninde ortalama ve standart sapması (`Mean + Std Pooling`, 1536 boyut) alınır ve 2 katmanlı `MLP` (`LayerNorm → Dropout → Linear(1536→256) → GELU → Linear(256→1)`) ile sınıflandırılır.

---

### Yöntem 4 (ÖNERİLEN LİTERATÜR KATKISI): CA-WavLM-LoRA + Kalibrasyon (`src/models/proposed_ca_wavlm_lora.py`)
ASVspoof 5 sonrası (2025–2026) literatürde bildirilen 3 büyük zayıflığı tek bir hafif mimaride çözer:

1. **Çok Katmanlı Öğrenilebilir Füzyon (Learnable Multi-Layer Weighted Fusion):**
   - WavLM'in tüm **13 ara katmanı** ($L_0, L_1, \dots, L_{12}$) öğrenilebilir ağırlıklarla birleştirilir:
     $$H_{\text{fused}} = \sum_{l=0}^{12} \alpha_l H^{(l)}, \quad \alpha_l = \frac{e^{w_l}}{\sum_{j=0}^{12} e^{w_j}}$$
   - **Neden önemli?** Vocoder ve faz hataları erken akustik katmanlarda ($L_1$–$L_5$), konuşma doğallığı hataları üst katmanlarda ($L_8$–$L_{12}$) yakalanır. Ayrıca $\alpha_l$ ağırlıkları doğrudan **Açıklanabilir Yapay Zeka (XAI)** çıktısı verir.
2. **Parametre-Verimli LoRA (Low-Rank Adaptation, $r=8, \alpha=16$):**
   - Transformer'ın `q_proj, k_proj, v_proj, out_proj` matrislerine düşük ranklı adaptasyon eklenir ($W' = W_0 + \frac{\alpha}{r}BA$). Toplam parametrelerin yalnızca **~%1–2'si** güncellenir; 16 GB VRAM'e rahatça sığar ve aşırı öğrenmeyi önler.
3. **Attentive Statistics Pooling (ASP):**
   - Her 20 ms'lik ses çerçevesine dikkat ağırlığı vererek sahte iz taşıyan anları öne çıkarır.
4. **Codec-Aware Artırma + Label-Smoothed BCE ($\epsilon = 0.05$):**
   - Telefon/VoIP/gürültü artırması ile sıkıştırılmış gerçek seslerde yanlış alarmı düşürür; label smoothing logit patlamasını frenler.
5. **Sızıntısız Cross-Fold Post-Hoc Temperature Scaling:**
   - Her fold $k$'nın ham logitleri, yalnızca **diğer 4 fold** üzerinde Negatif Log-Olabilirlik (NLL) minimize edilerek öğrenilen tek bir pozitif sıcaklık parametresi $T_k > 0$ ile ölçeklenir: $\hat{z} = z / T_k$.
   - Sıralamayı (EER/AUC) hiç bozmadan **$\text{C}_{\text{llr}}$ ve ECE kalibrasyon hatalarını** dramatik biçimde iyileştirir.

---

## 4. Kullanılan Değerlendirme Metrikleri

### A. Ders/Rapor Zorunlu Metrikleri
- **Accuracy:** $\frac{TP + TN}{TP + TN + FP + FN}$
- **Precision (Kesinlik):** $\frac{TP}{TP + FP}$ (Sahte dediklerimizin ne kadarı gerçekten sahte?)
- **Recall (Duyarlılık):** $\frac{TP}{TP + FN}$ (Gerçekten sahte olanların ne kadarını yakaladık?)
- **F1-Score (F-measure):** $2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$

### B. Ses Adli Bilişim (ASVspoof 5) Literatür Metrikleri
- **ROC-AUC:** Tüm eşik değerleri boyunca ayrım gücü ($1.0$ mükemmel).
- **EER (Equal Error Rate, % ↓):** Yanlış kabul oranı ile yanlış ret oranının eşitlendiği hata yüzdesi (**düşük daha iyi**).
- **minDCF (Minimum Detection Cost Function ↓):** ASVspoof 5 Track 1 ana maliyet metriği ($\pi_{\text{spoof}}=0.05, C_{\text{miss}}=1, C_{\text{fa}}=10$; $[0,1]$ arası, **düşük daha iyi**).
- **ECE (Expected Calibration Error ↓):** Modelin verdiği olasılık güveni ile gerçek doğruluk arasındaki ortalama sapma (**düşük daha iyi**).
- **$\text{C}_{\text{llr}}$ (Cost of Log-Likelihood Ratios ↓):** Olasılık kalibrasyon maliyeti ($0$ mükemmel, $1$ rastgele, $>1$ aşırı özgüvenli tehlikeli model).
- **Bonafide FPR (% ↓):** Sıkıştırılmış gerçek insan sesini yanlışlıkla "sahte" sanma oranı.
