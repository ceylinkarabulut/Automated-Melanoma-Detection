# Automated Melanoma Detection

A computer-vision pipeline for classifying skin lesion images as **benign** or **malignant (melanoma)** using the ISIC 2017 dataset. The project uses frozen pretrained backbones for feature extraction and an SVM classifier. Built as a team project (see [Contributors](#contributors)).

For the full project history, experiments, results and decisions (in Turkish), see [docs/SUREC.md](docs/SUREC.md).

## Current Best: Frozen Feature Extraction + SVM

```
Dermoskopi Goruntüsü -> Lezyon Crop -> [Preprocessing] -> Frozen Backbone -> SVM -> Melanom/Benign
```

1. **Load split**: read image/mask pairs and labels from a train/test CSV (`dataset.py`).
2. **Balance training set**: augment the minority class (shift, zoom, rotation) so the classes are balanced; augmentation is applied to the training split only (`augmentation.py`).
3. **Crop lesion**: extract the lesion bounding box using the segmentation mask, resize to the backbone's input size.
4. **Preprocessing** (optional): color constancy (Shades of Gray) or BRI soft blend to normalize illumination.
5. **Extract features**: run the cropped image through a frozen pretrained backbone. Features are cached on disk as `.npy` files (`modern_backbones.py`).
6. **Classify**: train an RBF-kernel SVM with grid search over C and gamma (7 x 6 x 10-fold CV = 420 fits). Decision threshold is tuned via OOF balanced accuracy (`classifier.py`).
7. **Evaluate**: confusion-matrix metrics (accuracy, sensitivity, specificity, PPV, NPV, Dice), ROC-AUC and PR-AUC on the held-out test split (`evaluation.py`). Results are saved to `results/` as JSON.

### Top Results

| Model | Preprocessing | AUC | Sensitivity | Specificity | Accuracy |
|-------|--------------|-----|-------------|-------------|----------|
| DINOv2 ViT-L/14 | Color Constancy | **0.8926** | 0.7863 | 0.8613 | 0.8467 |
| DINOv2 ViT-L/14 | BRI Soft Blend | 0.8908 | 0.7265 | 0.8696 | 0.8417 |
| DINOv2 ViT-L/14 | None | 0.8895 | 0.7009 | 0.8716 | 0.8383 |
| DINOv2 ViT-L/14 reg4 | None | 0.8889 | **0.8376** | 0.8282 | 0.8300 |

### Supported Backbones

DINOv2 ViT-L/14, DINOv2 ViT-L/14 reg4, Swin V2 Base, ConvNeXt V2 Base, ViT-L/16 (ImageNet-21k), EfficientNet V2-M, EVA-02 Large, MONET, PanDerm Large.

## Experiments

All experiments are organized under `experiments/` with separate folders, run scripts, and results:

| # | Folder | Description | Best AUC |
|---|--------|-------------|----------|
| 01 | `01_baseline_resnet/` | ResNet-101 baseline | 0.8148 |
| 02 | `02_enhancement_maps/` | PCA x BRI x SAT patch enhancement | 0.8148 |
| 03 | `03_modern_backbones/` | 7 modern backbone comparison | 0.8895 |
| 04 | `04_preprocessing/` | Color constancy, BRI soft blend | **0.8926** |
| 05 | `05_tta/` | Test-Time Augmentation (8 dihedral) | 0.8757 |
| 06 | `06_domain_specific/` | MONET, PanDerm (dermatology models) | 0.8755 |

See [experiments/README.md](experiments/README.md) for details on each experiment.

## Legacy Pipeline: Bag-of-Visual-Words

The original BoVW pipeline (`main.py`) extracts patches from the lesion area, enhances them with PCA/BRI/SAT maps, clusters patch features into a visual dictionary, and classifies per-image histograms with SVM. This approach was superseded by the global crop + modern backbone pipeline above.

## Data

The pipeline expects a `data/` directory (gitignored) with:

```
data/
  train/
    images/                     # <image_id>.jpg
    masks/                      # <image_id>_segmentation.png
    augmented/                  # created at runtime
  test/
    images/
    masks/
  train_ground_truth.csv        # columns: image_id, melanoma
  test_ground_truth.csv
```

This matches the layout of the ISIC 2017 melanoma classification dataset. All tunable paths and hyperparameters live in `config.py`.

## Setup

```bash
pip install -r requirements.txt
```

A CUDA-capable GPU is used automatically if available (falls back to CPU otherwise).

## Contributors

Team project for an image processing course. Feature extraction/pipeline/evaluation, preprocessing, patch enhancement, and dataset handling were split across the team, with the BoVW stage built together.
