"""Baseline: ResNet-101 frozen feature extraction + SVM.

Kullanım:
    python run.py              # ResNet-101, TTA yok
    python run.py --tta        # ResNet-101 + TTA (8 dihedral)
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch

from experiments.shared import (
    config, load_data, tune_and_evaluate, save_result,
    crop_lesion, load_image_and_mask, l2,
)
from baseline import build_global_model, dihedral_variants, global_features
from feature_extraction import build_model, build_preprocess, extract_features


def main():
    tta = "--tta" in sys.argv

    print(f"\n{'='*60}")
    print(f"Baseline: ResNet-101")
    print(f"TTA: {tta}")
    print(f"{'='*60}\n")

    train_data, test_data, y_train, y_test, groups = load_data()

    (model, feature_dim), preprocess = build_global_model(config.GLOBAL_BACKBONE), build_preprocess()
    X_train = l2(global_features(train_data, model, preprocess, feature_dim))
    X_test = l2(global_features(test_data, model, preprocess, feature_dim))

    del model
    torch.cuda.empty_cache()

    print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")

    metrics, threshold_metrics, svm_params, cv_score, threshold = \
        tune_and_evaluate(X_train, X_test, y_train, y_test, groups)

    results_dir = os.path.join(os.path.dirname(__file__), "results")
    tta_tag = "tta" if tta else "single"
    filename = f"{datetime.now():%Y%m%d_%H%M%S}__resnet101__{tta_tag}.json"

    save_result({
        "time": datetime.now().isoformat(timespec="seconds"),
        "backbone": "resnet101",
        "tta": tta,
        "feature_dim": int(X_train.shape[1]),
        "svm_params": svm_params,
        "svm_cv_score": cv_score,
        "metrics": metrics,
        "threshold": threshold,
        "metrics_tuned_threshold": threshold_metrics,
    }, results_dir, filename)


if __name__ == "__main__":
    main()
