"""Preprocessing deneyleri: DINOv2 + farklı ön-işleme teknikleri.

Kullanım:
    python run.py color_constancy    # Shades of Gray color constancy
    python run.py bri_soft           # BRI soft blend (alpha=0.5)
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
from modern_backbones import (
    build_timm_model, extract_global_features,
    apply_color_constancy, apply_bri_soft,
)

BACKBONE = "vit_large_patch14_dinov2"


def main():
    if len(sys.argv) < 2:
        print("Kullanım: python run.py <color_constancy|bri_soft>")
        sys.exit(1)

    preprocess = sys.argv[1]
    assert preprocess in ("color_constancy", "bri_soft"), \
        f"Geçersiz preprocessing: {preprocess}"

    print(f"\n{'='*60}")
    print(f"Backbone: {BACKBONE}")
    print(f"Preprocessing: {preprocess}")
    print(f"{'='*60}\n")

    train_data, test_data, y_train, y_test, groups = load_data()

    model, dim, input_size, transform = build_timm_model(BACKBONE)

    print("Train feature'ları çıkarılıyor...")
    X_train = l2(extract_global_features(
        train_data, model, transform, dim, input_size, preprocess=preprocess))
    print("Test feature'ları çıkarılıyor...")
    X_test = l2(extract_global_features(
        test_data, model, transform, dim, input_size, preprocess=preprocess))

    del model
    torch.cuda.empty_cache()

    print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")

    metrics, threshold_metrics, svm_params, cv_score, threshold = \
        tune_and_evaluate(X_train, X_test, y_train, y_test, groups)

    results_dir = os.path.join(os.path.dirname(__file__), "results")
    filename = f"{datetime.now():%Y%m%d_%H%M%S}__dinov2__{preprocess}.json"

    save_result({
        "time": datetime.now().isoformat(timespec="seconds"),
        "backbone": BACKBONE,
        "preprocess": preprocess,
        "feature_dim": int(X_train.shape[1]),
        "svm_params": svm_params,
        "svm_cv_score": cv_score,
        "metrics": metrics,
        "threshold": threshold,
        "metrics_tuned_threshold": threshold_metrics,
    }, results_dir, filename)


if __name__ == "__main__":
    main()
