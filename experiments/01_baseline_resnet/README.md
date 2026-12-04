# 01 — Baseline: ResNet-101

## Ne Yapıyor?
ImageNet üzerinde eğitilmiş ResNet-101'den frozen feature extraction + SVM sınıflandırması.
Bu, projemizin **referans noktası** — diğer tüm deneyleri buna karşı kıyaslıyoruz.

## Pipeline
1. Lezyon bounding box'ı kırpılır (mask kullanarak)
2. 224×224'e resize edilir
3. ResNet-101'in avgpool katmanından 2048 boyutlu feature vektörü çıkarılır
4. L2 normalize edilir
5. SVM (RBF kernel) ile sınıflandırılır

## Çalıştırma
```bash
python run.py          # Vanilla
python run.py --tta    # + Test-Time Augmentation
```

## Sonuçlar (Tuned Threshold)

| Varyant | AUC | SENS | SPEC | ACC |
|---------|-----|------|------|-----|
| ResNet-101 | 0.8148 | 0.6581 | 0.8344 | 0.8000 |
| ResNet-101 + TTA | 0.8109 | 0.4957 | 0.9151 | 0.8333 |

## Yorum
- Baseline olarak makul bir AUC (0.81)
- TTA sensitivite'yi dramatik düşürüyor (0.66 → 0.50), specificity artsa da genel AUC düşüyor
- Modern backbone'lar bu baseline'ı önemli ölçüde geçiyor (DINOv2: 0.89)
