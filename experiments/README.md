# Experiments — ISIC 2017 Melanoma Detection

Bu klasör, ISIC 2017 melanom tespit projemizin tüm deneylerini düzenli bir yapıda barındırır.

## Pipeline Özeti

```
Dermoskopi Görüntüsü → Lezyon Crop → [Preprocessing] → Frozen Backbone → SVM → Melanom/Benign
```

- **Veri:** 2000 train (→ 3252 augmented) + 600 test
- **Feature extraction:** Frozen pretrained backbone → L2 normalize
- **Classifier:** SVM (RBF), 7C × 6γ × 10-fold CV = 420 fit
- **Threshold:** OOF balanced accuracy ile optimize

## Deney Grupları

| # | Klasör | Açıklama | En İyi AUC |
|---|--------|----------|------------|
| 01 | `01_baseline_resnet/` | ResNet-101 baseline | 0.8148 |
| 02 | `02_enhancement_maps/` | PCA×BRI×SAT harita iyileştirme | 0.8148* |
| 03 | `03_modern_backbones/` | 7 modern backbone karşılaştırması | **0.8895** |
| 04 | `04_preprocessing/` | Color constancy, BRI soft blend | **0.8926** |
| 05 | `05_tta/` | Test-Time Augmentation (8 dihedral) | 0.8757 |
| 06 | `06_domain_specific/` | MONET, PanDerm (dermatoloji modelleri) | 0.8755 |

*Enhancement maps baseline'ı iyileştirmedi.

## Top-5 Sonuçlar

| Sıra | Deney | AUC | SENS | SPEC | ACC |
|------|-------|-----|------|------|-----|
| 1 | DINOv2 + color constancy | 0.8926 | 0.7863 | 0.8613 | 0.8467 |
| 2 | DINOv2 + BRI soft | 0.8908 | 0.7265 | 0.8696 | 0.8417 |
| 3 | DINOv2 (vanilla) | 0.8895 | 0.7009 | 0.8716 | 0.8383 |
| 4 | DINOv2 reg4 | 0.8889 | **0.8376** | 0.8282 | 0.8300 |
| 5 | DINOv2 + TTA | 0.8757 | 0.7692 | 0.8406 | 0.8267 |

## Çalıştırma

Her deney kendi klasöründe bağımsız çalıştırılabilir:

```bash
cd experiments/03_modern_backbones
python run.py vit_large_patch14_dinov2
```

Ortak kod `shared/` altında — root'taki modüllerden re-export eder.

## Yapı

```
experiments/
├── README.md                  ← Bu dosya
├── shared/                    ← Ortak altyapı (config, dataset, SVM, evaluation)
│   └── __init__.py
├── 01_baseline_resnet/        ← ResNet-101 baseline
│   ├── run.py
│   ├── results/
│   └── README.md
├── 02_enhancement_maps/       ← PCA/BRI/SAT haritaları
│   ├── run.py
│   ├── results/
│   └── README.md
├── 03_modern_backbones/       ← Modern backbone karşılaştırması
│   ├── run.py
│   ├── results/
│   └── README.md
├── 04_preprocessing/          ← Color constancy, BRI soft blend
│   ├── run.py
│   ├── results/
│   └── README.md
├── 05_tta/                    ← Test-Time Augmentation
│   ├── run.py
│   ├── results/
│   └── README.md
└── 06_domain_specific/        ← MONET, PanDerm
    ├── run.py
    ├── results/
    └── README.md
```

## Yapılacaklar

- [ ] Enhancement maps: çarpma yerine concatenation veya farklı fusion dene
- [ ] DINOv2 reg4 + threshold tuning ile sensitivity/specificity dengesini optimize et
- [ ] Fine-tuning: DINOv2 son katmanlarını ISIC verisine uyarla
- [ ] Ensemble: Top backbone'ların feature'larını birleştir
- [ ] Farklı classifier denemeleri (LightGBM, MLP)
