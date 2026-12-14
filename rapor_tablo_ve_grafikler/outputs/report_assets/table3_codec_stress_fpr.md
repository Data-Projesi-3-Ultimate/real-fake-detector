# Tablo 3: Sıkıştırılmış Gerçek Seslerde Yanlış Alarm Oranı (Bonafide FPR % — Düşük Daha İyi)

| Kanal / Codec Koşulu | k-NN (MFCC+LFCC) | Random Forest (MFCC+LFCC) | LightGBM (MFCC+LFCC) | 2D CNN ResNet-18 (Log-Mel) | WavLM-Base+ Baseline (Frozen) | Proposed CA-WavLM-LoRA (Raw) |
| --- | --- | --- | --- | --- | --- | --- |
| clean_bonafide | 15.50% | 3.50% | 2.90% | 0.50% | 2.70% | 0.10% |
| telephony_g711 | 11.00% | 13.60% | 5.80% | 17.40% | 8.60% | 0.10% |
| voip_whatsapp | 99.40% | 82.20% | 56.30% | 8.50% | 18.40% | 2.00% |
| noisy_channel | 100.00% | 98.80% | 98.00% | 6.50% | 46.60% | 1.40% |
