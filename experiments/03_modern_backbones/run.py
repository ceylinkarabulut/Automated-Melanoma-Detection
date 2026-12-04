"""Modern Backbone karşılaştırması: timm modelleriyle frozen feature extraction + SVM.

Kullanım:
    python run.py                                    # Tümünü çalıştır
    python run.py vit_large_patch14_dinov2            # Tek backbone
    python run.py swinv2_base_window12to16_192to256   # Tek backbone
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from datetime import datetime
import numpy as np
import torch

from experiments.shared import (
    config, load_data, tune_and_evaluate, save_result, l2,
    crop_lesion, load_image_and_mask,
)
from modern_backbones import (
    BACKBONES, build_timm_model, extract_global_features, extract_batch, dihedral_variants,
)

STANDARD_BACKBONES = [
    "vit_large_patch14_dinov2",
    "vit_large_patch14_reg4_dinov2",
    "swinv2_base_window12to16_192to256",
    "convnextv2_base",
    "vit_large_patch16_224.augreg_in21k_ft_in1k",
    "tf_efficientnetv2_m.in21k_ft_in1k",
    "eva02_large_patch14_224",
]


def run_single(backbone_name):
    print(f"\n{'='*60}")
    print(f"Backbone: {backbone_name}")
    print(f"{'='*60}\n")

    train_data, test_data, y_train, y_test, groups = load_data()

    model, dim, input_size, transform = build_timm_model(backbone_name)

    print("Train feature'ları çıkarılıyor...")
    X_train = l2(extract_global_features(train_data, model, transform, dim, input_size))
    print("Test feature'ları çıkarılıyor...")
    X_test = l2(extract_global_features(test_data, model, transform, dim, input_size))

    del model
    torch.cuda.empty_cache()

    print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")

    metrics, threshold_metrics, svm_params, cv_score, threshold = \
        tune_and_evaluate(X_train, X_test, y_train, y_test, groups)

    results_dir = os.path.join(os.path.dirname(__file__), "results")
    safe_name = backbone_name.replace("/", "_").replace(".", "_")
    filename = f"{datetime.now():%Y%m%d_%H%M%S}__{safe_name}.json"

    save_result({
        "time": datetime.now().isoformat(timespec="seconds"),
        "backbone": backbone_name,
        "feature_dim": int(X_train.shape[1]),
        "svm_params": svm_params,
        "svm_cv_score": cv_score,
        "metrics": metrics,
        "threshold": threshold,
        "metrics_tuned_threshold": threshold_metrics,
    }, results_dir, filename)


def main():
    if len(sys.argv) < 2 or sys.argv[1] == "all":
        for name in STANDARD_BACKBONES:
            try:
                run_single(name)
            except Exception as e:
                print(f"HATA ({name}): {e}")
    else:
        run_single(sys.argv[1])


if __name__ == "__main__":
    main()
