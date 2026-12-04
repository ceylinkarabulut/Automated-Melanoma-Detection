# 05 — Test-Time Augmentation (TTA)

## Ne Yapıyor?
Test sırasında her görüntünün 8 dihedral varyantını (4 rotasyon × 2 flip) oluşturur,
her birinden ayrı feature çıkarır ve ortalamasını alır.

**Mantık:** Dermoskopi görüntülerinde lezyonun yönü anlamsız — model farklı açılardan
bakarak daha robust bir temsil üretmeli.

## Dihedral Grup (8 varyant)
```
Orijinal → 90° → 180° → 270°
Flip     → 90° → 180° → 270°
```

## Çalıştırma
```bash
python run.py    # DINOv2 ViT-L/14 + TTA
```

**Not:** GPU-yoğun — 518px'de 8 varyant/görüntü = 8× daha fazla hesaplama. ~30.800 feature
extraction (3852 görüntü × 8). GPU sıcaklığını izleyin.

## Sonuçlar (Tuned Threshold)

| Varyant | AUC | SENS | SPEC | ACC |
|---------|-----|------|------|-----|
| DINOv2 + TTA | 0.8757 | 0.7692 | 0.8406 | 0.8267 |
| DINOv2 vanilla (referans) | 0.8895 | 0.7009 | 0.8716 | 0.8383 |

## Yorum
- TTA vanilla'dan **düşük** (0.8757 vs 0.8895 AUC)
- DINOv2 zaten rotasyona dayanıklı feature'lar üretiyor (self-supervised eğitim bunu sağlıyor)
- 8 varyantın ortalaması ayırt edici bilgiyi bulanıklaştırıyor olabilir
- Sensitivity artıyor (0.70 → 0.77) ama specificity düşüyor (0.87 → 0.84) — net fayda yok
