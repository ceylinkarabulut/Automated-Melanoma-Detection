# 03 — Modern Backbone Karşılaştırması

## Ne Yapıyor?
Farklı modern pretrained modelleri feature extractor olarak kullanıyor.
Tüm modeller frozen (ağırlıklar sabit), sadece çıkardıkları feature vektörleri
SVM'e veriliyor.

## Çalıştırma
```bash
python run.py                                    # Tüm backbone'ları sırayla çalıştır
python run.py vit_large_patch14_dinov2            # Tek backbone
python run.py swinv2_base_window12to16_192to256   # Başka bir backbone
```

## Desteklenen Backbone'lar

| Backbone | Tip | Girdi | Feature Dim |
|----------|-----|-------|-------------|
| DINOv2 ViT-L/14 | Vision Transformer | 518px | 1024 |
| DINOv2 ViT-L/14 reg4 | Vision Transformer | 518px | 1024 |
| Swin V2 Base | Shifted Window Transformer | 256px | 1024 |
| ConvNeXt V2 Base | CNN (modernized) | 224px | 1024 |
| ViT-L/16 (ImageNet-21k) | Vision Transformer | 224px | 1024 |
| EfficientNet V2-M | CNN (NAS) | 384px | 1280 |
| EVA-02 Large | Vision Transformer | 224px | 1024 |

## Sonuçlar (Tuned Threshold)

| Backbone | AUC | SENS | SPEC | ACC |
|----------|-----|------|------|-----|
| **DINOv2 ViT-L/14** | **0.8895** | 0.7009 | 0.8716 | 0.8383 |
| DINOv2 ViT-L/14 reg4 | 0.8889 | 0.8376 | 0.8282 | 0.8300 |
| ViT-L/16 (ImageNet-21k) | 0.8666 | 0.6581 | 0.8613 | 0.8217 |
| ConvNeXt V2 Base | 0.8567 | 0.7607 | 0.8054 | 0.7967 |
| Swin V2 Base | 0.8456 | 0.6667 | 0.8592 | 0.8217 |
| EfficientNet V2-M | 0.7791 | 0.6581 | 0.7805 | 0.7567 |
| EVA-02 Large | 0.7658 | 0.5128 | 0.8344 | 0.7717 |

## Yorum
- **DINOv2 açık ara en güçlü** — self-supervised pretraining bu görev için en iyi feature üretiyor
- DINOv2 reg4 en yüksek sensitivity'ye sahip (0.8376) — melanom tespitinde kritik
- EVA-02 ve EfficientNet V2 beklenenden zayıf kaldı
- CNN vs Transformer: Transformer'lar bu görevde genelde daha iyi
