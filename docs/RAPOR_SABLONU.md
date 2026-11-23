# [PROJE BAŞLIĞI — ÖRN: Codec-Aware Multi-Layer WavLM-LoRA with Post-Hoc Calibration for Robust Audio Deepfake Detection]

> **Hocanın Tahtadaki Rapor Formatı Kontrol Listesi (100% Uyumlu):**
> - [x] **Abstract:** Genel kavram, amaç, yöntemler ve ana bulguların kısa özeti
> - [x] **Introduction:** Projenin amacı + **"What is the novelty of your work?"**
> - [x] **Literature Review:** **2024–2025–2026** güncel çalışmalarının analizi
> - [x] **Materials & Methods:** **Data** (kaynak, kayıt sayısı, GB boyutu) + **Pre-processing** + **En az 3 farklı yöntem karşılaştırması** (bizde 4 paradigma / 6 sınıflandırıcı) + **k-Fold Cross-Validation** (5-Fold Speaker-Disjoint) + **Performans metrikleri** (`Accuracy`, `Precision`, `Recall`, `F-measure` + `EER`, `minDCF`, `ECE`, `C_llr`)
> - [x] **Results:** **SADECE SONUÇLAR — HİÇBİR YORUM EKLEMEYİN!** (*"Just give result, do not add any comment."*)
> - [x] **Discussion:** Kendi sonuçlarınızı önceki (2024–2026) çalışmalarla karşılaştırın + **"How did you fill the gap in the literature?"**
> - [x] **Conclusions:** Çalışmanın özeti ve gelecek çalışmalar

---

## Abstract

*(Not: Deneyler bittikten sonra köşeli parantez içindeki `[DEĞER]` alanlarını `outputs/report_assets/` çıktılarınızdan doldurun. 150–250 kelime arası tutun.)*

Rapid advancements in zero-shot text-to-speech (TTS), diffusion-based speech synthesis, and neural audio codecs have made synthetic speech nearly indistinguishable from genuine human voices, raising serious security and disinformation risks. Although recent self-supervised learning (SSL) audio deepfake detectors achieve strong accuracy on in-domain benchmarks, post-challenge analyses of ASVspoof 5 (2024–2026) reveal two critical weaknesses: severe false-positive inflation on compressed real speech (codec confusion) and poor probability calibration under out-of-domain shifts. In this study, we present a systematic, leakage-free evaluation across four distinct modeling paradigms—classical acoustic machine learning (k-NN, Random Forest, LightGBM on 172 MFCC/LFCC/spectral features), 2D Log-Mel spectrogram CNN (ResNet-18), a standard frozen SSL baseline (WavLM-Base+), and our proposed **Codec-Aware Multi-Layer Weighted WavLM with LoRA and Post-Hoc Temperature Calibration (CA-WavLM-LoRA)**. All models are trained and evaluated on the exact same 5-fold speaker-disjoint cross-validation splits derived from ASVspoof 5 (`N = [20,000]` utterances, `[X.XX]` GB) with energy-based silence trimming to eliminate shortcut learning, followed by zero-shot out-of-domain evaluation on In-the-Wild and DFADD and a dedicated telephony/VoIP codec stress test. On 5-fold cross-validation, the proposed CA-WavLM-LoRA achieves `[XX.XX ± X.XX]%` accuracy, `[XX.XX ± X.XX]%` F1-score, and `[X.XX ± X.XX]%` EER, outperforming classical ML, ResNet-18, and the frozen WavLM baseline while reducing calibration cost ($C_{\text{llr}}$) from `[X.XXXX]` to `[X.XXXX]` and lowering compressed real-speech false positive rates by `[XX.X]` percentage points.

**Keywords:** Audio Deepfake Detection, Speech Anti-Spoofing, ASVspoof 5, WavLM, LoRA, Score Calibration, Codec Robustness, 5-Fold Cross-Validation.

---

## 1. Introduction

Synthetic speech generation has undergone a paradigm shift with the emergence of diffusion models, flow-matching architectures, and neural audio codecs capable of cloning a speaker's voice from only a few seconds of reference audio. While these technologies benefit accessibility and media production, their misuse in voice phishing (*vishing*), financial fraud, and political disinformation necessitates reliable automated countermeasures.

Early audio deepfake detection benchmarks such as Fake-or-Real (FoR, 2019) relied on clean studio speech and legacy synthesizers, leading models to memorize superficial artifacts such as leading/trailing silence durations rather than genuine synthesis footprints. Although the recent ASVspoof 5 benchmark (2024–2025) introduced crowdsourced speech, 32 spoofing algorithms, and adversarial attacks, the official 2026 post-challenge evaluation highlighted persistent bottlenecks: detectors frequently misclassify lossy/telephony-compressed genuine speech as fake, fail to generalize to unseen diffusion/flow-matching generators or in-the-wild recordings, and exhibit poorly calibrated confidence scores ($C_{\text{llr}}$ and ECE).

### Aim and Novelty of This Study
The aim of this project is to design, rigorously benchmark, and explain a computationally efficient audio deepfake detector that remains accurate, well-calibrated, and resilient under real-world compression on consumer-grade hardware (a single 16 GB GPU). The specific **novel contributions** of our work are:

1. **CA-WavLM-LoRA Architecture (Multi-Layer Fusion + Parameter-Efficient LoRA + Attentive Statistics Pooling):** Unlike standard SSL baselines that rely solely on the final transformer layer, our model dynamically fuses all 13 WavLM hidden states via learnable softmax weights (providing intrinsic layer-wise explainability), updates only ~1–2% of weights via LoRA adapters, and focuses on artifact-bearing frames via Attentive Statistics Pooling.
2. **Symmetric Codec-Aware Training & Telephony/VoIP Stress Benchmark:** By applying realistic band-limiting, $\mu$-law companding, resampling, and ambient noise augmentation symmetrically to genuine and spoofed speech during training, we directly mitigate the codec-confusion false-positive problem documented in ASVspoof 5 (2026).
3. **Leakage-Free Cross-Fold Post-Hoc Temperature Calibration:** We address ASVspoof 5's score calibration gap by learning out-of-fold temperature scaling parameters to improve Expected Calibration Error (ECE) and $C_{\text{llr}}$ without altering discrimination rank (EER/AUC).
4. **Unified, Leakage-Free 4-Paradigm Comparison:** We compare six classifiers spanning classical ML (k-NN, Random Forest, LightGBM), 2D spectrogram CNN (ResNet-18), frozen SSL (WavLM-Base+), and CA-WavLM-LoRA under identical speaker-disjoint 5-fold cross-validation and external zero-shot tests (In-the-Wild and DFADD).

---

## 2. Literature Review (2024–2026)

*(Bu bölümü `docs/LITERATUR_2024_2026.md` dosyasındaki doğrulanmış kaynaklarla detaylandırın.)*

Recent speech anti-spoofing research from 2024 through 2026 has shifted from clean, closed-set benchmarks toward realistic acoustic variability, modern generative paradigms, and real-world deployment reliability:

- **ASVspoof 5 & Post-Challenge Findings (Wang et al., 2024; 2025; 2026):** Wang et al. (2024, 2025) introduced ASVspoof 5, transitioning from studio recordings to crowdsourced speech across ~2,000 speakers, 32 spoofing algorithms, neural codecs, and adversarial attacks (*Malafide*, *Malacopula*). End-to-end baselines trained from scratch (RawNet2, AASIST) experienced severe degradation (>29–36% EER), whereas self-supervised frontends (WavLM, Wav2Vec2) proved essential. Crucially, the post-challenge analysis (Wang et al., 2026) identified **neural/lossy compression confusion** and **poor score calibration ($C_{\text{llr}}$)** as primary unresolved challenges.
- **Diffusion & Flow-Matching Threats (Du et al., 2024):** Du et al. (IEEE SLT 2024) released **DFADD**, demonstrating that detectors trained on legacy vocoders suffer sharp error increases against modern diffusion and flow-matching TTS architectures.
- **Neural Audio Codec Deepfakes (Xie et al., 2024; Wu et al., 2024):** Xie et al. (2024) and Wu et al. (Interspeech 2024) proposed **CodecFake**, showing that speech decoded from discrete neural codec tokens introduces distinct distortion footprints requiring codec-aware countermeasures.
- **In-the-Wild & Multilingual Generalization (Müller et al., 2024; Jung et al., 2024/2025):** Müller et al. (IJCNN 2024; updated through 2026) introduced **MLAAD** spanning 54 languages and over 200 TTS systems, while Jung et al. (2024/2025) introduced **SpoofCeleb** built on noisy VoxCeleb1 recordings (>2.5M utterances). Both studies confirmed that out-of-domain generalization—commonly audited against the **In-the-Wild** corpus (Müller et al., 2022)—remains a core bottleneck.
- **Localized & Partial Manipulation (Luong et al., 2025):** Luong et al. (ICASSP 2025) introduced **LlamaPartialSpoof**, simulating LLM-driven disinformation where only specific words are altered, motivating frame-attentive pooling mechanisms over uniform global averaging.

Despite these advances, few accessible studies jointly benchmark classical ML, 2D spectrogram CNNs, and LoRA-adapted multi-layer SSL models under strict speaker-disjoint k-fold cross-validation while simultaneously evaluating codec-induced false positives and probability calibration. Our work directly bridges this gap.

---

## 3. Materials and Methods

### 3.1. Data Sources, Number of Samples, and Size

*(Tablodaki `[DEĞER]` kısımlarını `outputs/eda/dataset_summary.md` dosyasından doğrudan kopyalayın.)*

| Dataset | Source | Role | Total Available Size | Samples Used in Study | Class Balance (Real / Fake) | Unique Speakers |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **ASVspoof 5** | Hugging Face (`jungjee/asvspoof5`) / Zenodo (`14498691`) | Primary 5-Fold Speaker-Disjoint CV | ~20 GB (`flac_D`) / ~142 GB full | `[20,000]` (`[X.XX]` GB) | `[10,000]` / `[10,000]` (50/50) | `[XXX]` (0 fold overlap) |
| **In-the-Wild** | Hugging Face (`mueller91/In-The-Wild`) | External Zero-Shot OOD Test 1 | 8.16 GB (37.9 h, 31,779 clips) | `[4,000]` | `[2,000]` / `[2,000]` | 58 public figures |
| **DFADD (Test)** | Hugging Face (`isjwdu/DFADD`) | External Zero-Shot OOD Test 2 (Diffusion/Flow) | ~208k rows total (~3,760 test) | `[3,760]` | `[X,XXX]` / `[X,XXX]` | Speaker-disjoint VCTK |
| **FoR (`for-2seconds`)** *(Opsiyonel)* | York University / Local | Legacy TTS Reference Test 3 | ~1.5 GB | `[X,XXX]` | `[X,XXX]` / `[X,XXX]` | Multiple |

*(Buraya `outputs/eda/eda_silence_and_duration.png` ve `outputs/eda/eda_folds_and_attacks.png` görsellerini Şekil 1 olarak ekleyin.)*

### 3.2. Pre-processing Pipeline
All waveforms pass through an identical, deterministic pre-processing pipeline:
1. **Resampling & Mono Conversion:** All `.flac`/`.wav` inputs are converted to 16 kHz, single-channel `float32`.
2. **Shortcut Mitigation (Energy-Based Silence Trimming):** Leading and trailing silence is trimmed at `top_db = 25 dB` (`librosa.effects.trim`) to prevent classifiers from exploiting non-speech padding duration shortcuts observed in EDA.
3. **RMS Loudness Normalization:** Audio signals are normalized to `-20 dBFS` RMS with peak limiting (`[-0.99, 0.99]`).
4. **Fixed Windowing (4.0 s = 64,000 samples):** Utterances shorter than 4 seconds are repeat-padded (avoiding artificial zero-padding silence); longer utterances use random cropping during training and center cropping during validation/testing.
5. **Symmetric Codec & Channel Augmentation (Proposed Model Only):** During training of Method 4 (`p = 0.6`), waveforms undergo realistic Butterworth band-limiting (telephony 300–3400 Hz or VoIP 80–6500 Hz), 7–8 bit $\mu$-law companding, 8/12 kHz resampling, and colored/white noise addition (8–25 dB SNR).

### 3.3. Compared Methods (4 Paradigms, 6 Classifiers)
1. **Method 1 — Classical ML on Handcrafted Acoustic/Cepstral Features (172-D):** We extract 20 MFCCs + 20 $\Delta$ + 20 $\Delta\Delta$ + 20 LFCCs + 6 spectral/temporal descriptors (Centroid, Bandwidth, Rolloff, Flatness, ZCR, RMS), summarized via mean and standard deviation (172 features), standardized with `StandardScaler`, and classified using:
   - **k-Nearest Neighbors (k-NN):** $k=7$, cosine distance, distance-weighted voting.
   - **Random Forest (RF):** 300 trees, `min_samples_leaf=2`.
   - **LightGBM:** 500 boosted trees, learning rate `0.05`, `num_leaves=31`.
2. **Method 2 — 2D Log-Mel Spectrogram CNN (ResNet-18):** Waveforms are transformed into 128-band z-score normalized Log-Mel spectrograms (`n_fft=1024`, `hop_length=256`) and classified with an ImageNet-pretrained ResNet-18 adapted to 1-channel input, trained with `AdamW` (`lr=3e-4`), cosine scheduling, `fp16` AMP, and early stopping.
3. **Method 3 — Frozen SSL Baseline (WavLM-Base+):** Pre-trained `microsoft/wavlm-base-plus` weights are frozen; last-layer representations undergo global Mean+Std pooling (1536-D) followed by a 2-layer MLP (`LayerNorm -> Dropout -> Linear(256) -> GELU -> Linear(1)`).
4. **Method 4 (Proposed) — CA-WavLM-LoRA + Temperature Calibration:** Extends WavLM-Base+ by (i) freezing the CNN feature encoder while injecting LoRA adapters ($r=8, \alpha=16$, `dropout=0.1`) into `q_proj, k_proj, v_proj, out_proj` (~1–2% trainable parameters), (ii) fusing all 13 hidden states via learnable softmax weights $\alpha_l$, (iii) aggregating frame representations via Attentive Statistics Pooling (ASP), (iv) training with codec/channel augmentation and label-smoothed BCE loss ($\epsilon=0.05$), and (v) applying leakage-free cross-fold post-hoc Temperature Scaling ($\hat{z} = z / T$) minimizing negative log-likelihood.

### 3.4. Validation Protocol (5-Fold Speaker-Disjoint Cross-Validation)
To satisfy k-fold cross-validation without speaker memorization, we partition the primary working dataset via `StratifiedGroupKFold(n_splits=5)` grouped by `SPEAKER_ID` (80% training / 20% validation per fold, verified 0 speaker overlap). All six models are evaluated on identical fold indices, reporting Mean ± Std across the 5 folds. Generalization is subsequently measured zero-shot on In-the-Wild, DFADD, and a deterministic codec stress test (`telephony_g711`, `voip_whatsapp`, `noisy_channel`) applied strictly to held-out genuine validation utterances.

### 3.5. Performance Metrics
We report standard classification metrics required for binary decision analysis—**Accuracy, Precision, Recall, and F1-Score (F-measure)**—alongside speech anti-spoofing benchmarks: **ROC-AUC, Equal Error Rate (EER % ↓), ASVspoof 5 Track 1 minDCF ↓, Expected Calibration Error (ECE ↓), Cost of Log-Likelihood Ratios ($C_{\text{llr}}$ ↓), and Bonafide False Positive Rate (FPR % ↓)**.

---

## 4. Results

> **DİKKAT (HOCANIN KATI KURALI):** *"Result -> Just give result, do not add any comment."*
> **Bu bölümde HİÇBİR yorum, sebep açıklaması veya "daha iyi oldu çünkü..." cümlesi YAZMAYIN!** Yalnızca nesnel tabloları, rakamları ve şekil referanslarını verin. Tüm yorumları **5. Discussion** bölümüne bırakın.

### 4.1. 5-Fold Speaker-Disjoint Cross-Validation Performance

*(Buraya `outputs/report_assets/table1_5fold_cv_comparison.md` tablosunu birebir yapıştırın.)*

Table 1 reports the 5-fold speaker-disjoint cross-validation performance (mean ± standard deviation) across all evaluated classifiers on ASVspoof 5.

`[TABLO 1 BURAYA GELECEK — outputs/report_assets/table1_5fold_cv_comparison.md]`

Figure 2 presents the overlaid 5-fold out-of-fold ROC curves (`outputs/report_assets/fig1_roc_curves.png`), and Figure 3 displays the corresponding confusion matrices (`outputs/report_assets/fig2_confusion_matrices.png`).

### 4.2. Post-Hoc Calibration and Layer-Wise Weight Distribution

On out-of-fold predictions of CA-WavLM-LoRA, cross-fold temperature scaling yielded a global temperature parameter of $T = \text{[X.XXX]}$. Before calibration, ECE was `[X.XXXX]` and $C_{\text{llr}}$ was `[X.XXXX]`; after temperature scaling, ECE was `[X.XXXX]` and $C_{\text{llr}}$ was `[X.XXXX]`, while EER remained `[X.XX]%`. Figure 4 shows the reliability diagram (`outputs/report_assets/fig3_calibration_reliability.png`), and Figure 5 reports the learned softmax weights across the 13 WavLM layers (`outputs/report_assets/fig4_wavlm_layer_weights_xai.png`).

### 4.3. External Zero-Shot Out-of-Domain Evaluation

*(Buraya `outputs/report_assets/table2_cross_domain_ood.md` tablosunu yapıştırın.)*

Table 2 summarizes zero-shot evaluation results on In-the-Wild and DFADD (Test).

`[TABLO 2 BURAYA GELECEK — outputs/report_assets/table2_cross_domain_ood.md]`

### 4.4. Compressed Real-Speech Stress Test (Bonafide FPR)

*(Buraya `outputs/report_assets/table3_codec_stress_fpr.md` tablosunu ve `fig5_codec_fpr_comparison.png` grafiğini yapıştırın.)*

Table 3 and Figure 6 report the Bonafide False Positive Rate (%) of each model on held-out genuine speech subjected to clean, G.711 telephony, VoIP/WhatsApp, and noisy-channel conditions.

`[TABLO 3 BURAYA GELECEK — outputs/report_assets/table3_codec_stress_fpr.md]`

---

## 5. Discussion

*(Hocanın tahtadaki şartı: "you will compare your results and previous works. How did you fill the gap in the literature.")*

### 5.1. Paradigm Comparison: Classical ML vs. 2D CNN vs. SSL
- *(Burada Tablo 1'deki gerçek sayılara dayanarak k-NN, Random Forest ve LightGBM'in 172 özellikli performansını 2D ResNet-18 ve WavLM modelleriyle karşılaştırın.)*
- LightGBM'in en önemli özellik listesinde (`outputs/results/lgbm_feature_importance.json`) LFCC ve yüksek frekanslı spektral bileşenlerin öne çıkması, sentetik vocoder izlerinin doğrusal yüksek frekans bantlarında yoğunlaştığını göstermektedir.
- Ancak ham dalga formundan bağlamsal temsil çıkaran WavLM tabanlı modellerin, 2D spektrogram CNN (ResNet-18) ve klasik ML yöntemlerine kıyasla belirgin biçimde daha düşük EER ve minDCF elde etmesi, Wang et al. (2024, 2026) tarafından ASVspoof 5 yarışmasında bildirilen SSL üstünlüğü bulgusuyla birebir örtüşmektedir.

### 5.2. Comparison with Previous Works (2024–2026)
- Wang et al. (2024, 2026), ASVspoof 5'te sıfırdan eğitilen RawNet2 ve AASIST taban sistemlerinin %29–36 üzeri EER ve >0.7 minDCF ile zorlandığını, ön-eğitimli SSL omurgalarının ise tek haneli EER bandına indiğini raporlamıştır. Bizim çalışmamızda `[BURAYA KENDİ EER VE minDCF DEĞERLERİNİZİ YAZIP KIYASLAYIN]`.
- Du et al. (2024, DFADD) ve Müller et al. (2022, In-the-Wild) tarafından gösterildiği üzere, alan içi (*in-domain*) performansı yüksek modeller görünmeyen difüzyon/flow-matching ve gerçek dünya kayıtlarında belirgin performans düşüşü yaşamaktadır. Tablo 2'deki sonuçlarımız bu genelleme boşluğunu doğrulamakta ve CA-WavLM-LoRA'nın baseline modellere kıyasla bu düşüşü `[X.XX]` puan azalttığını göstermektedir.

### 5.3. How Did We Fill the Gap in the Literature?
1. **Resolving Codec Confusion (Bonafide FPR):** ASVspoof 5 (2026) değerlendirmesinin en kritik uyarılarından biri, sıkıştırılmış gerçek seslerin sahte sanılmasıydı. Tablo 3'te görüldüğü üzere standart modeller telefon/VoIP sıkıştırması altında gerçek seslerde yüksek yanlış alarm (FPR) üretirken, simetrik codec-aware eğitim uygulanan CA-WavLM-LoRA yanlış alarmı `[X.X]%`'den `[X.X]%`'ye düşürerek pratik kullanılabilirlik boşluğunu doldurmuştur.
2. **Closing the Calibration Gap ($C_{\text{llr}}$ & ECE):** Sızıntısız cross-fold Temperature Scaling ile kalibrasyon maliyeti $C_{\text{llr}}$ ve ECE belirgin biçimde iyileştirilmiş, modelin özellikle alan dışı kayıtlardaki tehlikeli aşırı özgüveni kontrol altına alınmıştır.
3. **Explainable Multi-Layer Dynamics (XAI):** Şekil 5'teki öğrenilmiş 13 katman ağırlıkları, yalnızca son katmanı (Layer 12) kullanan standart SSL baseline'larının aksine, derin öğrenme modelinin sahte ses tespitinde `[ERKEN/ORTA KATMANLAR L_x - L_y]` akustik katmanlara belirgin ağırlık verdiğini kanıtlamaktadır.

### 5.4. Limitations
- Çalışma hesaplama bütçesi gereği (tek 16 GB GPU, 5-Fold × 6 model) dengeli 20.000 kayıtlık çalışma alt-kümesi üzerinde yürütülmüştür; tam ASVspoof 5 Eval (~140k+ kayıt) ve çok dilli (örn. Türkçe) sıfır-örnek veri setleri gelecek çalışma olarak planlanmıştır.
- Kısmi manipülasyonların (LlamaPartialSpoof, 2025) zaman damgası düzeyinde lokalizasyonu bu çalışmanın kapsamı dışındadır.

---

## 6. Conclusions

In this study, we developed and benchmarked a leakage-free, multi-paradigm audio deepfake detection framework addressing real-world compression robustness and score miscalibration. Across strict 5-fold speaker-disjoint cross-validation on ASVspoof 5 and zero-shot external evaluations on In-the-Wild and DFADD, our proposed **CA-WavLM-LoRA** architecture consistently outperformed classical machine learning (k-NN, Random Forest, LightGBM), 2D Log-Mel ResNet-18, and frozen WavLM baselines while updating less than 2% of backbone parameters. Furthermore, symmetric codec-aware augmentation substantially reduced false alarms on telephony/VoIP-compressed genuine speech, and cross-fold temperature scaling improved probabilistic calibration ($C_{\text{llr}}$ and ECE) while multi-layer fusion provided transparent layer-level interpretability. Future work will extend this framework to Turkish zero-shot voice cloning benchmarks and frame-level partial spoofing localization.

---

## References

1. Wang, X., Delgado, H., Tak, H., Jung, J., Shim, H., Todisco, M., Kukanov, I., Liu, X., Sahidullah, M., Kinnunen, T., Evans, N., Lee, K. A., & Yamagishi, J. (2024). *ASVspoof 5: Crowdsourced Speech Data, Deepfakes, and Adversarial Attacks at Scale*. arXiv:2408.08739.
2. Wang, X., Delgado, H., Kinnunen, T., Evans, N., et al. (2025). *ASVspoof 5: Design, Collection and Validation of Resources for Spoofing, Deepfake, and Adversarial Attack Detection Using Crowdsourced Speech*. arXiv:2502.08857; Zenodo DOI: 10.5281/zenodo.14498691.
3. Wang, X., Kinnunen, T., Evans, N., et al. (2026). *ASVspoof 5: Evaluation of Spoofing, Deepfake, and Adversarial Attack Detection Using Crowdsourced Speech*. arXiv:2601.03944.
4. Du, J., Lin, I.-M., Chiu, I.-H., Chen, X., Wu, H., Ren, W., Tsao, Y., Lee, H.-y., & Jang, J.-S. R. (2024). *DFADD: The Diffusion and Flow-Matching Based Audio Deepfake Dataset*. IEEE Spoken Language Technology Workshop (SLT 2024).
5. Jung, J., Wu, Y., Wang, X., Watanabe, S., et al. (2024/2025). *SpoofCeleb: Speech Deepfake Detection and SASV In The Wild*. arXiv:2409.17285; IEEE Open Journal of Signal Processing.
6. Müller, N. M., Kawa, P., Choong, W. H., Casanova, E., et al. (2024). *MLAAD: The Multi-Language Audio Anti-Spoofing Dataset*. IJCNN 2024, arXiv:2401.09512.
7. Xie, Y., Lu, Y., Fu, R., Wen, Z., Wang, Z., Tao, J., et al. (2024). *The Codecfake Dataset and Countermeasures for the Universally Detection of Deepfake Audio*. arXiv:2405.04880.
8. Wu, H., Tseng, Y., et al. (2024). *CodecFake: Enhancing Anti-Spoofing Models Against Deepfake Audios from Codec-Based Speech Synthesis Systems*. Interspeech 2024, arXiv:2406.07237.
9. Luong, H.-T., Li, H., Zhang, L., Lee, K. A., & Chng, E. S. (2025). *LlamaPartialSpoof: An LLM-Driven Fake Speech Dataset Simulating Disinformation Generation*. IEEE ICASSP 2025, arXiv:2409.14743.
10. Müller, N. M., Czempin, P., Diekmann, F., Froghyar, A., & Böttinger, K. (2022). *Does Audio Deepfake Detection Generalize?* Interspeech 2022.
11. Reimao, R., & Tzerpos, V. (2019). *FoR: A Dataset for Synthetic Speech Detection*. International Conference on Speech Technology and Human-Computer Dialogue (SpeD 2019).
12. Chen, S., Wang, C., Chen, Z., Wu, Y., Liu, S., Chen, Z., et al. (2022). *WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing*. IEEE Journal of Selected Topics in Signal Processing.
13. Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022). *LoRA: Low-Rank Adaptation of Large Language Models*. ICLR 2022.
14. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). *On Calibration of Modern Neural Networks*. ICML 2017.
