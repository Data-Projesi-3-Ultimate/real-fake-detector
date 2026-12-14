# Veri Seti ve EDA Özeti (Rapor İçin Hazır Tablo)

| Özellik | Değer |
| :--- | :--- |
| İndirilen / Eşleşen Toplam Kayıt | **140,950** (18.30 GB) |
| 5-Fold CV Dengeli Çalışma Seti | **20,000** (2.58 GB) |
| Gerçek (Bonafide, 0) / Sahte (Spoof, 1) | **10,000** / **10,000** |
| Benzersiz Konuşmacı Sayısı | **760** (Fold'lar arası çakışma: **0**) |
| Farklı Sahte Sentez/Saldırı Tipi | **8** |
| Ortalama Ses Süresi (EDA örneklemi) | **6.92 sn** |
| Ortalama Kenar Sessizliği (Gerçek vs. Sahte) | **0.328 sn** vs. **0.257 sn** |

> **Ön-İşleme Notu:** Gerçek ve sahte kayıtlar arasındaki baş/son sessizlik farkının model tarafından kısayol (*shortcut*) olarak ezberlenmesini önlemek için tüm seslere `top_db=25.0` enerji tabanlı sessizlik kırpması uygulanmıştır.
