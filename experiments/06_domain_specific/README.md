# 06 — Dermatolojiye Özel Modeller

## Ne Yapıyor?
Dermatoloji veri setleri üzerinde özel olarak eğitilmiş modellerin feature'larını
genel amaçlı modeller ile karşılaştırıyor.

## Modeller

### MONET (suinleelab)
- **Tip:** CLIP (Contrastive Language-Image Pretraining)
- **Eğitim verisi:** Dermatoloji görüntüleri + metin açıklamaları
- **Kullanım:** Sadece vision encoder (ViT-B/16, dim=768)
- **Kaynak:** `suinleelab/monet` (HuggingFace)

### PanDerm Large
- **Tip:** Self-supervised Vision Transformer (ViT-L/16)
- **Eğitim verisi:** Dermoskopi görüntüleri
- **Özellik:** Dermoskopi spesifik self-supervised pretraining
- **Dim:** 1024

## Çalıştırma
```bash
python run.py monet          # MONET
python run.py panderm_large  # PanDerm
```

## Sonuçlar (Tuned Threshold)

| Model | AUC | SENS | SPEC | ACC |
|-------|-----|------|------|-----|
| PanDerm Large | 0.8755 | 0.6923 | 0.8427 | 0.8133 |
| MONET | 0.8277 | 0.6239 | 0.8468 | 0.8033 |
| DINOv2 ViT-L/14 (referans) | 0.8895 | 0.7009 | 0.8716 | 0.8383 |

## Yorum
- **Genel amaçlı DINOv2, dermatolojiye özel modellerden daha iyi**
- Olası nedenler:
  - DINOv2'nin eğitim verisi çok daha büyük (142M görüntü vs dermatoloji veri setleri)
  - Self-supervised objective (DINO) daha transferable feature'lar öğretiyor
  - MONET'in CLIP objective'i sınıflandırma için optimal olmayabilir
- PanDerm, MONET'ten daha iyi — self-supervised > CLIP bu görevde
