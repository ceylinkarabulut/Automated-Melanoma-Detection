"""Test-Time Augmentation (TTA) deneyi: DINOv2 + 8 dihedral varyant.

Kullanım:
    python run.py    # DINOv2 ViT-L/14 + TTA
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from datetime import datetime
import numpy as np
import torch

from experiments.shared import (
    config, load_data, tune_and_evaluate, save_result, l2,
)
from modern_backbones import build_timm_model, extract_global_features

BACKBONE = "vit_large_patch14_dinov2"


def main():
    print(f"\n{'='*60}")
    print(f"Backbone: {BACKBONE}")
    print(f"TTA: True (8 dihedral)")
    print(f"{'='*60}\n")

    train_data, test_data, y_train, y_test, groups = load_data()

    model, dim, input_size, transform = build_timm_model(BACKBONE)

    print("Train feature'ları çıkarılıyor (TTA)...")
    X_train = l2(extract_global_features(
        train_data, model, transform, dim, input_size, tta=True))
    print("Test feature'ları çıkarılıyor (TTA)...")
    X_test = l2(extract_global_features(
        test_data, model, transform, dim, input_size, tta=True))

    del model
    torch.cuda.empty_cache()

    print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")

    metrics, threshold_metrics, svm_params, cv_score, threshold = \
        tune_and_evaluate(X_train, X_test, y_train, y_test, groups)

    results_dir = os.path.join(os.path.dirname(__file__), "results")
    filename = f"{datetime.now():%Y%m%d_%H%M%S}__dinov2__tta.json"

    save_result({
        "time": datetime.now().isoformat(timespec="seconds"),
        "backbone": BACKBONE,
        "tta": True,
        "tta_variants": 8,
        "feature_dim": int(X_train.shape[1]),
        "svm_params": svm_params,
        "svm_cv_score": cv_score,
        "metrics": metrics,
        "threshold": threshold,
        "metrics_tuned_threshold": threshold_metrics,
    }, results_dir, filename)


if __name__ == "__main__":
    main()
