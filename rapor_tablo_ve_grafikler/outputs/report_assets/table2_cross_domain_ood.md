# Tablo 2: Çapraz Veri Seti (Zero-Shot Out-of-Domain) Test Sonuçları

## IN_THE_WILD
| Model | Accuracy (%) | Precision (%) | Recall (%) | F1 (%) | EER (%) ↓ | minDCF ↓ | ECE ↓ | C_llr ↓ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| k-NN (MFCC+LFCC) | 34.17 | 37.40 | 46.95 | 41.63 | 66.60 | 1.0000 | 0.4545 | 5.3622 |
| Random Forest (MFCC+LFCC) | 29.38 | 16.76 | 10.40 | 12.84 | 72.50 | 1.0000 | 0.3676 | 1.3335 |
| LightGBM (MFCC+LFCC) | 28.82 | 20.49 | 14.70 | 17.12 | 72.47 | 1.0000 | 0.5943 | 3.7831 |
| 2D CNN ResNet-18 (Log-Mel) | 43.18 | 14.36 | 2.75 | 4.62 | 73.20 | 0.9995 | 0.5588 | 7.8849 |
| WavLM-Base+ Baseline (Frozen) | 70.05 | 68.97 | 72.90 | 70.88 | 30.50 | 0.8120 | 0.1439 | 1.1000 |
| Proposed CA-WavLM-LoRA (Raw) | 67.65 | 92.84 | 38.25 | 54.18 | 17.27 | 0.4602 | 0.2812 | 1.3199 |
| Proposed CA-WavLM-LoRA (Calibrated) | 67.65 | 92.84 | 38.25 | 54.18 | 17.27 | 0.4602 | 0.2982 | 1.9183 |

## DFADD_TEST
| Model | Accuracy (%) | Precision (%) | Recall (%) | F1 (%) | EER (%) ↓ | minDCF ↓ | ECE ↓ | C_llr ↓ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| k-NN (MFCC+LFCC) | 78.54 | 90.48 | 81.73 | 85.88 | 25.20 | 0.5765 | 0.1262 | 0.9221 |
| Random Forest (MFCC+LFCC) | 71.74 | 94.57 | 68.57 | 79.50 | 25.02 | 0.5254 | 0.2516 | 0.7778 |
| LightGBM (MFCC+LFCC) | 68.63 | 88.12 | 70.20 | 78.14 | 33.24 | 0.7405 | 0.2120 | 1.2189 |
| 2D CNN ResNet-18 (Log-Mel) | 65.94 | 95.75 | 60.03 | 73.80 | 27.54 | 0.5821 | 0.3135 | 2.3823 |
| WavLM-Base+ Baseline (Frozen) | 58.96 | 87.47 | 56.77 | 68.85 | 39.00 | 0.8923 | 0.3162 | 1.5961 |
| Proposed CA-WavLM-LoRA (Raw) | 40.45 | 98.72 | 25.80 | 40.91 | 31.58 | 0.6555 | 0.5626 | 1.7303 |
| Proposed CA-WavLM-LoRA (Calibrated) | 40.45 | 98.72 | 25.80 | 40.91 | 31.58 | 0.6555 | 0.5781 | 2.5887 |
