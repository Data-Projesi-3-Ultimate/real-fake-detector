# Güncel Literatür Taraması (2024–2025–2026) — Doğrulanmış Kaynaklar

Bu doküman, hocanızın tahtada özellikle yuvarlak içine aldığı **"Literature Review: 2024–2025–2026"** şartı için doğrulanmış, gerçek akademik makaleleri, bulgularını ve bizim projemizin doldurduğu boşlukları özetler.

---

## 1. 2024–2026 Temel Çalışmaları Özet Tablosu

| Çalışma (Yıl) | Yazarlar / Yayın Yeri | Odak / Veri Seti | Ana Bulgu ve Kısıt (Literatür Boşluğu) |
| :--- | :--- | :--- | :--- |
| **ASVspoof 5 Challenge Overview** (2024) | Wang, X., Delgado, H., Kinnunen, T., Evans, N. vd. — `arXiv:2408.08739` | ~2.000 konuşmacı, *crowdsourced* MLS İngilizce, 32 saldırı, ilk kez adversarial saldırılar | Temiz stüdyo verisinden gerçekçi gürültülü koşullara geçildiğinde geleneksel uçtan uca modeller (**RawNet2**, **AASIST**) **%29–36 üzeri EER** ile ağır performans kaybı yaşar; **WavLM / Wav2Vec2** gibi ön-eğitimli SSL modelleri kritik üstünlük sağlar. |
| **ASVspoof 5 Database & Resource** (2025) | Wang, X., Delgado, H., Kinnunen, T., Evans, N. vd. — `arXiv:2502.08857`, Zenodo `14498691` | ~142 GB, speaker-disjoint Train/Dev/Eval, neural codec & adversarial (*Malafide*, *Malacopula*) | Konuşmacı ayrık (*speaker-disjoint*) tasarım ve codec/kanal koşulları değerlendirme standardı haline geldi; ancak modeller hâlâ okuma metni (*read speech*) önyargısı taşır. |
| **ASVspoof 5 Post-Challenge Analysis** (2026) | Wang, X., Kinnunen, T., Evans, N. vd. — `arXiv:2601.03944` | 53 katılımcı ekibin final sonuç analizi | **İki kritik açık belgelendi:** (1) Neural codec ve sıkıştırma altında detektörler gerçek sesi sahte sanmakta; (2) Neredeyse tüm modellerin **skor kalibrasyonu ($\text{C}_{\text{llr}}$ / $\text{actDCF}$)** zayıf ve alan dışı (*out-of-domain*) dağılımda aşırı özgüven üretiyor. |
| **DFADD** (2024) | Du, J., Lin, I.-M., Chiu, I.-H., Chen, X., Wu, H., Lee, H.-y. vd. — *IEEE SLT 2024* | ~208.000 örnek; **Difüzyon ve Flow-Matching** tabanlı modern TTS'ler | Eski vocoder artefaktlarına odaklanan detektörler difüzyon/flow-matching modellerinde ciddi hata artışı yaşar; modern sentez ailelerinde çapraz test zorunludur. |
| **CodecFake** (2024) | Xie, Y., Lu, Y., Fu, R., Tao, J. vd. (`arXiv:2405.04880`); Wu, H., Tseng, Y. vd. (*Interspeech 2024*, `arXiv:2406.07237`) | Neural Audio Codec (SpeechTokenizer, AudioDec, AcademiCodec) sentezli sesler | Audio-LLM'lerin kullandığı ayrık codec token'larından üretilen sesler klasik spektrogram/MFCC modellerini aşar; codec farkındalıklı (*codec-aware*) eğitim şarttır. |
| **SpoofCeleb** (2024–2025) | Jung, J., Wu, Y., Wang, X., Watanabe, S. vd. — `arXiv:2409.17285`, *IEEE OJSP* | VoxCeleb1 üzerine >2.5M kayıt, 1.251 konuşmacı, 23 TTS, gürültülü gerçek ortam | Temiz veride eğitilen modeller gerçek dünya gürültüsünde başarısız olur; *in-the-wild* değerlendirmesi olmadan bildirilen başarı yanıltıcıdır. |
| **MLAAD** (2024–2026) | Müller, N. M., Kawa, P., Choong, W. H. vd. — *IJCNN 2024* (`arXiv:2401.09512`), v10/v11 (2026) | ~1.153 saat, 205 TTS modeli, 54 dil | Tek bir üretici veya dile aşırı uyum (*overfitting*) yapan modeller farklı mimarilerde hızla çöker; mimari çeşitliliği ham veri hacminden daha belirleyicidir. |
| **LlamaPartialSpoof** (2025) | Luong, H.-T., Li, H., Zhang, L., Lee, K. A., Chng, E. S. — *IEEE ICASSP 2025* (`arXiv:2409.14743`) | ~130 saat kısmi sahtecilik (LLM + TTS ile cümle içi kelime değişimi) | Tüm dosya yerine belirli çerçevelerde yoğunlaşan manipülasyonlar nedeniyle tek tip ortalama havuzlama (*mean pooling*) yetersiz kalır; **dikkat tabanlı çerçeve havuzlama (*attentive pooling*)** öne çıkar. |
| **In-the-Wild** *(Referans OOD Testi)* | Müller, N. M., Czempin, P., Diekmann, F. vd. — *Interspeech 2022* | 37.9 saat (31.779 kayıt), 58 politikacı/ünlü, sosyal medya & YouTube | 2024–2026 çalışmalarında dahi alan dışı genellemenin (*zero-shot generalization*) en güvenilir turnusol testi olarak kullanılmaktadır. |
| **Fake-or-Real (FoR)** *(Klasik Referans)* | Reimao, R., Tzerpos, V. — *SpeD 2019* | ~195k–198k kayıt (`original`, `norm`, `2sec`, `rerec`) | Sessizlik ve süre kısayolları (*shortcut learning*) konusunda farkındalık yaratsa da 2019 dönemi TTS'leri günümüz zero-shot/difüzyon klonlarını temsil etmez. |

---

## 2. Bizim Projemiz Literatürdeki Hangi Boşluğu Dolduruyor? (Discussion İçin Özet)

2024–2026 literatürü sentezlendiğinde **3 net boşluk** öne çıkmaktadır:

1. **Tek Paradigmalı ve Sızıntılı Kıyaslama Sorunu:** Birçok giriş/uygulama çalışması yalnızca eski FoR verisi üzerinde tek bir model (MFCC+ML veya basit CNN) kurup konuşmacı çakışması (*speaker leakage*) ve sessizlik kısayollarını (*silence shortcut*) kontrol etmeden yüksek doğruluk raporlamaktadır.
   - **Çözümümüz:** Konuşmacı-ayrık (**0 çakışma**) **5-Fold StratifiedGroupKFold** protokolü, enerji tabanlı sessizlik kırpması ve **4 farklı paradigmanın (6 sınıflandırıcı: k-NN, RF, LightGBM, 2D ResNet-18, Frozen WavLM, CA-WavLM-LoRA)** birebir aynı bölmelerde adil karşılaştırması.
2. **Sıkıştırılmış Gerçek Seslerde Yanlış Alarm (Codec-Confusion) Sorunu (ASVspoof 5, 2026):** Gerçek insan sesleri telefon/VoIP/WhatsApp sıkıştırmasından geçtiğinde standart detektörler sıkıştırma bozulmasını yapay zekâ izi sanmaktadır.
   - **Çözümümüz:** Parametre-verimli **LoRA** + **13 Katmanlı Öğrenilebilir Füzyon** + **Simetrik Codec/Telefon Veri Artırması** ile çalışan **CA-WavLM-LoRA** mimarisi ve özel **Codec Stres Testi (Bonafide FPR ölçümü)**.
3. **Skor Kalibrasyonu ve Açıklanabilirlik Eksikliği (ASVspoof 5, 2026):** SOTA modeller bile iyi EER verirken güven olasılıkları ($\text{C}_{\text{llr}}$, ECE) bozuktur ve kara kutu (*black-box*) çalışır.
   - **Çözümümüz:** Sızıntısız **Cross-Fold Post-Hoc Temperature Scaling** ile kalibrasyon hatasını düşürmek ve öğrenilmiş **13 WavLM katman ağırlıklarını** görselleştirerek hangi akustik/fonetik katmanların sahte sesi yakaladığını açıklamak (XAI).
