# 04 — Preprocessing Yöntemleri

## Ne Yapıyor?
En iyi backbone (DINOv2 ViT-L/14) ile farklı preprocessing (ön-işleme) tekniklerini deniyor.
Amaç: dermoskopi cihazı kaynaklı aydınlatma ve renk farklılıklarını normalize etmek.

## Yöntemler

### Color Constancy (Shades of Gray)
Farklı dermoskopi cihazlarının yarattığı renk sapmasını azaltır. Finlayson (2004)
algoritması — Minkowski p-norm ile aydınlatma tahmini yapıp normalize eder.

**Parametreler:** `power=6` (Minkowski p-norm derecesi)

### BRI Soft Blend
Color constancy ile orijinal görüntünün alpha-karışımı. Hem renk normalizasyonu sağlar
hem orijinal bilgiyi korur.

**Parametreler:** `alpha=0.5` (karışım oranı)

## Çalıştırma
```bash
python run.py color_constancy    # Shades of Gray
python run.py bri_soft           # BRI soft blend
```

## Sonuçlar (Tuned Threshold)

| Preprocessing | AUC | SENS | SPEC | ACC |
|--------------|-----|------|------|-----|
| Color Constancy | 0.8926 | 0.7863 | 0.8613 | 0.8467 |
| BRI Soft Blend | 0.8908 | 0.7265 | 0.8696 | 0.8417 |
| Vanilla (referans) | 0.8895 | 0.7009 | 0.8716 | 0.8383 |

## Yorum
- Her iki yöntem de vanilla DINOv2'ye çok yakın (±0.003 AUC)
- Color constancy en yüksek sensitivity'yi sağlıyor (0.7863)
- Bu dataset'te aydınlatma varyasyonu büyük bir sorun değil gibi görünüyor
- Daha heterojen veri setlerinde (farklı hastaneler) daha faydalı olabilir
