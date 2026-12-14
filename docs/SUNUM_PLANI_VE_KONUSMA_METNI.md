# 7 Dakikalık Sunum Planı ve Konuşma Metinleri (Yusuf • Tarık • İsmail)

> **Toplam Süre:** **7 dakika sunum** + **3 dakika soru-cevap** = 10 dakika  
> **Toplam Slayt:** **9 Slayt** (kısa, görsel ağırlıklı, yazıya boğulmamış)  
> **Kural:** Slayt başına ortalama **40–50 saniye**. Slaytlara uzun paragraf koymayın; sadece 3–4 kısa madde ve hazır `.png` grafiklerinizi koyun.

---

## Hızlı Zaman ve İş Bölümü Özeti

| Konuşmacı | Slaytlar | Süre | Anlatacağı Konu |
| :--- | :--- | :---: | :--- |
| **Yusuf** | Slayt 1 – 3 | **~2 dk 15 sn** | Problem, 2024–2026 Literatürdeki Boşluk, Bizim Yeniliğimiz (Novelty) ve Veri Seti / 5-Fold Kurulumu |
| **Tarık** | Slayt 4 – 6 | **~2 dk 15 sn** | 4 Farklı Yöntem (6 Model), Bizim CA-WavLM-LoRA Yaklaşımımız (sade dille) ve 5-Fold Ana Sonuçlar |
| **İsmail** | Slayt 7 – 9 | **~2 dk 30 sn** | Gerçek Dünya Testi (In-the-Wild), Telefon/WhatsApp Stres Testi, Kalibrasyon + 13 Katman XAI ve Kapanış |
| **Üçünüz Birden** | Soru-Cevap | **3 dk** | Hocanın muhtemel soruları (en altta hazır cevaplar var) |

*(Tüm grafikler indirdiğiniz `rapor_tablo_ve_grafikler/outputs/` klasörünün içinde hazırdır.)*

---

# BÖLÜM 1 — YUSUF (Slayt 1 – 3 | Toplam ~2 dk 15 sn)

### Slayt 1: Kapak ve Problem (0:00 – 0:40 | 40 sn)
* **Slaytta ne olsun:**
  * **Başlık:** *Real vs. Fake Speech Deepfake Detector (CA-WavLM-LoRA)*
  * **Alt başlık:** Telefon/VoIP Sıkıştırmasına Dayanıklı ve Kalibreli Yapay Zekâ Ses Dedektörü
  * **Ekip:** Yusuf • Tarık • İsmail
  * **3 Kısa Madde:** Ses klonlama (vishing / dolandırıcılık) artıyor • Temiz kayıtta çalışan dedektörler gerçek hayatta çöküyor • Hedef: Az kaynakla gerçek dünyaya dayanıklı dedektör.

**Yusuf'un Konuşma Metni (Slayt 1):**
> "Merhaba hocam, arkadaşlar. Biz Yusuf, Tarık ve İsmail. Projemizde bir ses kaydının gerçek insan sesi mi yoksa yapay zekâ üretimi — yani deepfake — mi olduğunu tespit eden bir model geliştirdik ve 6 farklı yöntemi adil bir şekilde karşılaştırdık. Günümüzde birkaç saniyelik ses örneğiyle bir insanın sesini klonlamak çok kolaylaştı ve bu durum özellikle telefon dolandırıcılığı ve dezenformasyonda ciddi bir güvenlik riski yaratıyor."

---

### Slayt 2: 2024–2026 Literatür Boşluğu ve Bizim Yeniliğimiz (0:40 – 1:30 | 50 sn)
* **Slaytta ne olsun:**
  * **Sol Kutu — 2024–2026 Literatürdeki 2 Büyük Açık (ASVspoof 5, DFADD, CodecFake):**
    1. **Telefon/WhatsApp Sorunu:** Gerçek insan sesi sıkıştırmadan geçince mevcut modeller onu **sahte sanıp yanlış alarm** veriyor.
    2. **Aşırı Özgüven & Kara Kutu:** Modeller yanlış tahminde bile %99 emin görünüyor ve neden karar verdikleri açıklanmıyor.
  * **Sağ Kutu — Bizim Katkımız (Novelty):**
    * **CA-WavLM-LoRA:** 13 ses katmanını birden ağırlıklandırır (XAI) + LoRA ile sadece %1–2 parametreyi eğitir.
    * **Codec-Aware Eğitim:** Telefon/WhatsApp/gürültü efektleriyle eğitilir.
    * **Kalibrasyon:** Olasılık hatalarını sonradan düzeltir.

**Yusuf'un Konuşma Metni (Slayt 2):**
> "2024–2026 arası güncel literatüre — özellikle ASVspoof 5, DFADD ve CodecFake çalışmalarına — baktığımızda iki büyük boşluk gördük. Birincisi: Mevcut modeller temiz stüdyo sesinde iyi çalışsa da, gerçek bir insan sesi telefon ya da WhatsApp sıkıştırmasından geçtiğinde onu yapay zekâ sanıp yanlış alarm veriyor. İkincisi: Modellerin güven skorları kalibreli değil ve sadece son katmana baktıkları için kara kutu gibi çalışıyorlar.  
> Bizim literatüre kattığımız yenilik **CA-WavLM-LoRA** yaklaşımı: Modelimizi eğitim sırasında telefon, WhatsApp ve gürültü efektleriyle besliyoruz; tek katman yerine 13 katmanın tamamına bakıp hangi katmanın sahteliği yakaladığını görselleştiriyoruz; ayrıca sonradan sıcaklık kalibrasyonu uygulayarak olasılıkları güvenilir hâle getiriyoruz."

---

### Slayt 3: Veri Setleri, Ön-İşleme ve 5-Fold Kurulumu (1:30 – 2:15 | 45 sn)
* **Slaytta ne olsun:**
  * **Koyulacak Grafik:** `outputs/eda/eda_silence_and_duration.png` *(veya yanında `eda_folds_and_attacks.png`)*
  * **Kısa Özet Kutusu:**
    * **Ana Eğitim (ASVspoof 5):** 140.950 kayıt (18.3 GB) içinden dengeli **20.000 ses** (10.000 Gerçek / 10.000 Sahte, **760 konuşmacı**).
    * **5-Fold Speaker-Disjoint CV:** Aynı konuşmacı asla hem eğitimde hem testte yok (**0 sızıntı**).
    * **Harici Gerçek Dünya Testleri (Eğitimde HİÇ görülmedi):** `In-the-Wild` (YouTube/ünlüler) + `DFADD` (yeni nesil difüzyon TTS).
    * **Ön-İşleme:** 16 kHz mono, 4 sn pencere, ses seviyesi eşitleme + **baş/son sessizlik kırpması** (kısayol ezberini önlemek için).

**Yusuf'un Konuşma Metni (Slayt 3):**
> "Ana eğitim ve 5-Fold çapraz doğrulama için güncel **ASVspoof 5** veri setinden 760 farklı konuşmacıya ait, tam dengeli **20.000 ses** seçtik. Burada çok kritik bir kural uyguladık: **Speaker-Disjoint 5-Fold** — yani aynı konuşmacı asla hem eğitimde hem testte yer almadı, konuşmacı sızıntısı sıfır.  
> Ayrıca grafikte gördüğünüz gibi gerçek ve sahte seslerin başındaki sessizlik süreleri farklıydı; modeller bunu ezberlemesin diye tüm seslerde sessizlik kırpması yaptık. Modellerin gerçek dünya performansını görmek için de eğitimde hiç görmedikleri **In-the-Wild** ve **DFADD** setlerini harici test olarak ayırdık. Şimdi yöntemleri ve sonuçları anlatması için sözü Tarık'a bırakıyorum."

---

# BÖLÜM 2 — TARIK (Slayt 4 – 6 | Toplam ~2 dk 15 sn)

### Slayt 4: Karşılaştırılan 4 Yöntem Grubu (6 Model) (2:15 – 2:55 | 40 sn)
* **Slaytta ne olsun:**
  * **4 Kutu (soldan sağa basitten gelişmişe ok ile):**
    1. **Klasik ML (172 akustik özellik — MFCC/LFCC):** `k-NN`, `Random Forest`, `LightGBM`
    2. **2D Görüntü CNN:** Ses → Log-Mel Spektrogram → `ResNet-18`
    3. **Standart SSL Baseline:** Dondurulmuş `WavLM-Base+` *(sadece son katman)*
    4. **Önerilen Modelimiz:** `CA-WavLM-LoRA` *(13 katman füzyon + LoRA + Codec artırma + Kalibrasyon)*

**Tarık'ın Konuşma Metni (Slayt 4):**
> "Teşekkürler Yusuf. Adil bir kıyaslama yapabilmek için birebir aynı 5-Fold bölmelerde 4 farklı yaklaşımdan toplam **6 farklı sınıflandırıcı** eğittik.  
> İlk grupta klasik makine öğrenmesi için her sesten 172 akustik özellik çıkarıp **k-NN**, **Random Forest** ve **LightGBM** eğittik. İkinci yaklaşımda sesi 2 boyutlu spektrogram görüntüsüne çevirip **ResNet-18** ile sınıflandırdık. Üçüncü yaklaşımda hazır ses modeli olan **WavLM**'i dondurulmuş standart hâliyle referans aldık. Dördüncü olarak da bizim önerdiğimiz **CA-WavLM-LoRA** modelini geliştirdik."

---

### Slayt 5: Bizim Modelimiz (CA-WavLM-LoRA) Nasıl Çalışıyor? (2:55 – 3:40 | 45 sn)
* **Slaytta ne olsun:**
  * **Basit Akış Şeması (soldan sağa 5 kutu):**  
    `Ses + Telefon/WhatsApp Efekti` → `WavLM + LoRA (sadece ~%1–2 parametre eğitilir)` → `13 Katman Ağırlıklı Birleştirme` → `Dikkatli Havuzlama (ASP)` → `Kalibrasyonlu Gerçek/Sahte Skoru`
  * **3 Kısa Avantaj:**
    * Tüketici GPU'sunda (T4 16 GB) hızlı ve hafif eğitim
    * Sıkıştırma bozulmasını yapay zekâ iziyle karıştırmaz
    * Hangi katmanın önemli olduğunu kendi öğrenir

**Tarık'ın Konuşma Metni (Slayt 5):**
> "Önerdiğimiz modeli sade bir şekilde özetlersek 4 temel parçadan oluşuyor. Birincisi: Eğitim sırasında seslere telefon, WhatsApp ve gürültü bozulmaları ekliyoruz ki model sıkıştırılmış gerçek seslere alışsın. İkincisi: 94 milyon parametreli WavLM modelinin tamamını eğitmek yerine **LoRA** ile sadece %1–2'lik hafif adaptörler ekleyerek hem ezberlemeyi önlüyoruz hem de standart 16 GB GPU'da hızlıca eğitiyoruz. Üçüncüsü: Sadece son katmana değil **13 katmanın hepsine** öğrenilebilir ağırlıklarla bakıp sahte iz taşıyan anlara odaklanıyoruz. Son olarak da tahmin olasılıklarını sıcaklık ölçekleme ile kalibre ediyoruz."

---

### Slayt 6: 5-Fold Ana Karşılaştırma Sonuçları (3:40 – 4:30 | 50 sn)
* **Slaytta ne olsun:**
  * **Koyulacak Grafik:** `outputs/report_assets/fig1_roc_curves.png` *(yanına küçük özet tablo)*
  * **Özet Tablo (5-Fold Ortalama):**

| Model | Accuracy (%) | Precision (%) | Recall (%) | F1 (%) | EER (%) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| k-NN | 88.45 | 86.86 | 90.64 | 88.70 | 10.66 |
| Random Forest | 92.37 | 96.87 | 87.58 | 91.99 | 8.71 |
| LightGBM | 94.72 | 96.69 | 92.62 | 94.60 | 5.67 |
| WavLM Baseline (Frozen) | 95.43 | 96.54 | 94.28 | 95.39 | 4.43 |
| **CA-WavLM-LoRA (Bizim)** | **98.43** | **99.85** | **97.03** | **98.42** | **0.51** |
| 2D CNN ResNet-18* | 99.76 | 99.73 | 99.78 | 99.76 | 0.19 |

*(Altına ufak not: `*ResNet-18 kendi setinde yüksek görünse de sonraki slaytta gerçek dünya testinde çöküyor!`)*

**Tarık'ın Konuşma Metni (Slayt 6):**
> "5-Fold çapraz doğrulama sonuçlarına baktığımızda net bir yükseliş görüyoruz. Klasik modellerde k-NN **%88.45**, Random Forest **%92.37**, LightGBM **%94.72** doğruluk verdi. Standart dondurulmuş WavLM **%95.43** doğruluk ve **%4.43** EER'ye ulaştı.  
> Bizim önerdiğimiz **CA-WavLM-LoRA** ise standart WavLM'e göre hata oranını neredeyse 9 kat düşürerek **%98.43 doğruluk**, **%99.85 kesinlik**, **%98.42 F1** ve **%0.51 EER** elde etti.  
> Burada dikkatinizi bir noktaya çekmek istiyorum: **ResNet-18** kendi veri setinde %99.76 ile çok iyi görünüyor. Peki bu gerçekten öğrenme mi yoksa ezberleme mi? Şimdi asıl sürprizi — gerçek dünya ve telefon stres testlerini — anlatması için sözü İsmail'e bırakıyorum."

---

# BÖLÜM 3 — İSMAİL (Slayt 7 – 9 | Toplam ~2 dk 30 sn)

### Slayt 7: Gerçek Dünya Testi (In-the-Wild) — Ezberleme Tuzağı! (4:30 – 5:20 | 50 sn)
* **Slaytta ne olsun:**
  * **Koyulacak Grafik:** `rapor_tablo_ve_grafikler/outputs/report_assets/fig6_in_the_wild_ood_eer.png` *(ASVspoof 5 vs. In-the-Wild EER karşılaştırması — tek bakışta ResNet çöküşü & bizim başarı!)*
  * **Mini Özet Tablo (In-the-Wild — Eğitimde HİÇ Görülmemiş YouTube/Ünlü Sesleri):**

| Model | In-the-Wild EER (%) ↓ *(Düşük = İyi)* | minDCF ↓ | Durum |
| :--- | :---: | :---: | :--- |
| 2D CNN ResNet-18 | **73.20%** | 0.9995 | ❌ Ezberledi, tamamen çöktü |
| Klasik ML (k-NN / RF / LGBM) | **66.6% – 72.5%** | 1.0000 | ❌ Çöktü |
| WavLM Baseline (Frozen) | 30.50% | 0.8120 | ⚠️ Orta düzey |
| **CA-WavLM-LoRA (Bizim)** | **17.27%** | **0.4602** | ✅ **Açık ara en iyi genelleme!** |

  * **Altına tek cümle not:** *(Yeni nesil difüzyon seslerini içeren DFADD testinde de CA-WavLM-LoRA, Frozen WavLM'e göre EER'yi %39.0'dan %31.6'ya düşürdü ve %98.7 Precision verdi.)*

**İsmail'in Konuşma Metni (Slayt 7):**
> "Teşekkürler Tarık. Az önce Tarık'ın sorduğu sorunun cevabı tam olarak bu slaytta. Eğitimde hiç görmedikleri YouTube ve podcast kayıtlarından oluşan **In-the-Wild** testine soktuğumuzda, kendi verisinde %99.76 yapan **ResNet-18 %73.20 EER ile tamamen çöktü**. Klasik makine öğrenmesi modelleri de %66 ile %72 arası hatayla çöktü — yani kayıt ortamını ezberlemişler.  
> Standart WavLM %30.50 EER yaparken, **bizim önerdiğimiz CA-WavLM-LoRA %17.27 EER ile tüm modeller içinde açık ara en iyi gerçek dünya genellemesini sağladı** — standart WavLM'in neredeyse yarısı kadar hata yaptı. Benzer şekilde yeni nesil difüzyon TTS testinde (DFADD) de standart WavLM'i geride bıraktı."

---

### Slayt 8: Telefon / WhatsApp Stres Testi + Kalibrasyon & XAI (5:20 – 6:25 | 65 sn)
* **Slaytta ne olsun:**
  * **Sol Grafik:** `outputs/report_assets/fig5_codec_fpr_comparison.png` *(Telefon / WhatsApp / Gürültü altında yanlış alarm grafiği)*
  * **Sağ Grafik:** `outputs/report_assets/fig4_wavlm_layer_weights_xai.png` *(13 WavLM katmanı önem ağırlıkları — XAI)* *(İsterseniz küçük köşeye `fig3_calibration_reliability.png` de eklenebilir veya ayrı mini kutu olarak yazılır)*
  * **3 Çarpıcı Rakam:**
    * **Telefon (G.711) Yanlış Alarm:** ResNet `%17.4`, WavLM `%8.6` → **Bizim Model `%0.10`!**
    * **WhatsApp / Gürültü Yanlış Alarm:** Klasik ML `%56–100`, WavLM `%18.4–46.6` → **Bizim Model `%1.4 – %2.0`!**
    * **Kalibrasyon (ECE):** `0.0376` → **`0.0175` (%53.5 hata düşüşü!)**

**İsmail'in Konuşma Metni (Slayt 8):**
> "Asıl literatür katkımızı en net bu iki grafik kanıtlıyor. Soldaki grafikte gerçek insan seslerini **telefon (G.711)**, **WhatsApp** ve **gürültülü kanal** bozulmalarından geçirdik ve modellerin kaç kez gerçek sesi yanlışlıkla 'sahte' sandığına baktık.  
> Klasik modeller WhatsApp ve gürültüde %56 ile %100 arasında yanlış alarm verirken, standart WavLM gürültüde **%46.6**, ResNet-18 ise telefonda **%17.4** yanlış alarm verdi. **Bizim CA-WavLM-LoRA modelimiz ise telefonda %0.10, gürültüde %1.40, WhatsApp'ta sadece %2.00 yanlış alarm ile gerçek sesleri kusursuza yakın korudu.**  
> Sağdaki açıklanabilirlik grafiğimiz de çok önemli bir bilimsel bulgu verdi: Standart modeller sadece **12. son katmanı** kullanıyor; ama bizim modelimiz en az bilgi taşıyan katmanın 12. katman olduğunu, yapay zekâ izlerinin asıl **4. ve 5. erken akustik katmanlarda** yakalandığını ortaya çıkardı. Ayrıca sonradan uyguladığımız kalibrasyonla olasılık sapma hatasını (**ECE**) **%53.5 azalttık**."

---

### Slayt 9: Sonuç ve Gelecek Çalışmalar (6:25 – 7:00 | 35 sn)
* **Slaytta ne olsun:**
  * **4 Özet Madde:**
    1. Tek veri setinde yüksek skor aldatıcıdır (ResNet-18 %99.76 → In-the-Wild'da çöküş).
    2. **CA-WavLM-LoRA:** 5-Fold'da **%98.43 Acc / %0.51 EER**, In-the-Wild'da **%17.27 EER** (en iyi genelleme).
    3. Telefon/WhatsApp/gürültü yanlış alarmları **%0.1 – %2.0** seviyesine indirildi, kalibrasyon hatası **%53.5** azaldı.
    4. **Gelecek Çalışma:** Yeni alanlar (DFADD/difüzyon) için otomatik eşik uyarlaması ve Türkçe/çok dilli veri setleri (MLAAD).
  * **Kapanış:** *Teşekkürler — Sorularınızı alabiliriz.*

**İsmail'in Konuşma Metni (Slayt 9):**
> "Özetlemek gerekirse; bu çalışmada sadece yüksek doğruluk almak yerine gerçek dünyada çalışabilir bir ses dedektörü tasarladık. Sadece kendi verisinde %99.76 yapıp gerçek dünyada çöken modellere karşı, **CA-WavLM-LoRA** hem 5-Fold testinde %98.43 doğruluk verdi, hem telefon ve WhatsApp sıkıştırmasında yanlış alarmları %2'nin altına indirdi, hem de hiç görmediği gerçek dünya seslerinde en düşük hata oranına ulaştı. Gelecek çalışmalarda farklı sentez aileleri için dinamik eşik ayarı ve Türkçe veri setleriyle genişletmeyi hedefliyoruz. Dinlediğiniz için teşekkür ederiz, sorularınızı alabiliriz."

---

# BÖLÜM 4 — 3 DAKİKALIK SORU-CEVAP HAZIRLIĞI (Hoca Ne Sorar?)

Hocanın en muhtemel **6 sorusu** ve 1–2 cümlelik net, paniksiz cevapları *(kimin cevaplayacağını da bölüştürdüm)*:

1. **Soru (Yusuf cevaplasın): "Literatüre tam olarak yeni ne kattınız?"**
   > *"Hocam, 2026 ASVspoof 5 analizinde iki büyük sorun raporlandı: sıkıştırılmış gerçek seslerde yanlış alarm ve zayıf olasılık kalibrasyonu. Biz tek bir hafif modelde 13 katmanlı WavLM + LoRA + telefon/WhatsApp veri artırması + cross-fold kalibrasyonu birleştirerek yanlış alarmı %46'lardan %1.4'e, kalibrasyon hatasını %53.5'e indirdik ve katman bazlı açıklanabilirlik sunduk."*

2. **Soru (Tarık cevaplasın): "ResNet-18 kendi testinizde %99.76 yapmış, sizin modeliniz %98.43 — neden ResNet daha iyi değil?"**
   > *"Hocam tam da bu yüzden harici gerçek dünya testi (In-the-Wild) ve telefon stres testi yaptık. ResNet-18 ASVspoof 5'in kayıt özelliklerini ezberlediği için In-the-Wild'da %73.2 EER ile tamamen çöktü ve telefonda %17.4 yanlış alarm verdi. Bizim modelimiz ise eğitimde codec bozulmasıyla zorlandığı için ezberlemedi, In-the-Wild'da %17.27 EER ve telefonda %0.10 yanlış alarm ile çok daha güvenilir çalıştı."*

3. **Soru (İsmail cevaplasın): "In-the-Wild ve DFADD'da EER'niz iyi ama Recall düşük kalmış, neden?"**
   > *"Çok güzel bir nokta hocam: Modelimiz yeni bir ortama geçtiğinde sahte etiketi basma konusunda çok temkinli davrandı — bu yüzden Precision %92.8–%98.7 ile çok yüksek, varsayılan 0.5 eşiğinde Recall düşük kaldı. Eşik değerinden bağımsız metrik olan EER'de (%17.27) tüm modellerden çok daha iyiyiz; hedef ortama küçük bir eşik kalibrasyonu yapıldığında Recall doğrudan %80+ seviyesine çıkar."*

4. **Soru (Yusuf cevaplasın): "Neden normal k-Fold yerine Speaker-Disjoint 5-Fold yaptınız?"**
   > *"Normal k-Fold'da aynı kişinin sesi hem eğitimde hem testte olabiliyor; o zaman model 'bu ses yapay mı' yerine 'bu kişi Ahmet mi' diye ezberliyor. Biz StratifiedGroupKFold ile 760 konuşmacıyı sıfır çakışmayla 5 parçaya böldük."*

5. **Soru (Tarık cevaplasın): "LoRA ne işe yaradı, neden tüm WavLM'i eğitmediniz?"**
   > *"WavLM-Base+ 94 milyon parametreli; tamamını eğitmek hem çok büyük GPU istiyor hem de 20 bin seslik veride ezberlemeye yol açıyor. LoRA ile sadece %1–2 civarı ek ağırlık eğiterek tüketici seviyesi GPU'da hızlı, kararlı ve daha iyi genelleme yapan bir model elde ettik."*

6. **Soru (İsmail cevaplasın): "Bu model normal bir bilgisayarda çalışır mı?"**
   > *"Evet hocam, ekran kartı sadece 5-Fold eğitim aşamasında gerekliydi. Eğitilmiş ağırlık dosyasını indirdik; normal ekran kartsız bir laptopta (CPU ile) yeni bir ses kaydını ~1 saniyede gerçek veya sahte olarak sınıflandırabiliyor."*

---

## Sunum Öncesi 1 Dakikalık Prova Kontrol Listesi
- [ ] Telefon kronometresini açıp 3 kişi baştan sona **1 kere sesli prova** yapın (hedef: **6:30 – 7:00** arası bitirmek).
- [ ] Slayt 3'e `eda_silence_and_duration.png`, Slayt 6'ya `fig1_roc_curves.png`, Slayt 8'e `fig5_codec_fpr_comparison.png` ve `fig4_wavlm_layer_weights_xai.png` koyun *(yedek slayt olarak en sona `fig2_confusion_matrices.png` ve `fig3_calibration_reliability.png` ekleyebilirsiniz, hoca sorarsa açarsınız!)*.
- [ ] Kimse slayttan kelime kelime okumasın; konuşma metnindeki **kalın sayıları** aklınızda tutmanız yeterli.
