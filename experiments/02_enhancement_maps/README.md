# 02 — Enhancement Maps (Görüntü İyileştirme Haritaları)

## Ne Yapıyor?
Dermoskopi görüntülerindeki renk bilgisini vurgulamak için PCA, Brightness ve Saturation
haritaları hesaplanıyor. Bu haritalar orijinal görüntüyle **element-wise çarpılarak**
iyileştirilmiş patch'ler elde ediliyor.

## Harita Türleri
- **PCA:** Renk kanallarına PCA uygulayarak baskın olmayan renk varyasyonlarını öne çıkarır
- **BRI:** Her pikselin parlaklık farklılığını ölçer (kanal ortalamasından sapma)
- **SAT:** Doygunluğu (saturation) ters çevirir — az doygun bölgelere daha fazla ağırlık

## Çalıştırma
```bash
python run.py                     # PCA×BRI×SAT (varsayılan)
python run.py --maps pca,bri      # Sadece PCA ve BRI
python run.py --maps none         # Haritasız kontrol grubu
```

## Sonuçlar (Tuned Threshold)

| Haritalar | AUC | SENS | SPEC | ACC |
|-----------|-----|------|------|-----|
| Global crop (no maps) | 0.8148 | 0.6239 | 0.8613 | 0.8150 |
| Fusion: crop + PCA×BRI×SAT | 0.7804 | 0.6239 | 0.7723 | 0.7433 |
| Mean-pool + PCA×BRI×SAT | 0.7631 | 0.6325 | 0.7536 | 0.7300 |
| PCA + BRI (no SAT) | 0.6486 | 0.5299 | 0.6998 | 0.6667 |
| PCA + BRI + SAT (avg-pool) | 0.6583 | 0.5641 | 0.6418 | 0.6267 |

## Yorum
- Enhancement maps **baseline'ı iyileştirmedi**, aksine düşürdü
- Element-wise çarpma bilgi kaybına yol açıyor olabilir
- **Yapılacak:** Çarpma yerine concatenation veya farklı fusion yöntemleri denenmeli
