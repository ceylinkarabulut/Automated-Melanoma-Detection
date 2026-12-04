"""Dermatolojiye özel modeller: MONET ve PanDerm.

Kullanım:
    python run.py monet          # MONET (dermatoloji CLIP)
    python run.py panderm_large  # PanDerm Large (dermoskopi self-supervised)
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
    build_monet_model, build_panderm_model, extract_global_features,
)


def main():
    if len(sys.argv) < 2:
        print("Kullanım: python run.py <monet|panderm_large>")
        sys.exit(1)

    model_name = sys.argv[1]

    print(f"\n{'='*60}")
    print(f"Model: {model_name}")
    print(f"{'='*60}\n")

    train_data, test_data, y_train, y_test, groups = load_data()

    if model_name == "monet":
        model, dim, input_size, transform = build_monet_model()
    elif model_name == "panderm_large":
        model, dim, input_size, transform = build_panderm_model()
    else:
        raise ValueError(f"Bilinmeyen model: {model_name}")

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
    safe_name = model_name.replace("/", "_").replace(".", "_")
    filename = f"{datetime.now():%Y%m%d_%H%M%S}__{safe_name}.json"

    save_result({
        "time": datetime.now().isoformat(timespec="seconds"),
        "backbone": model_name,
        "domain_specific": True,
        "feature_dim": int(X_train.shape[1]),
        "svm_params": svm_params,
        "svm_cv_score": cv_score,
        "metrics": metrics,
        "threshold": threshold,
        "metrics_tuned_threshold": threshold_metrics,
    }, results_dir, filename)


if __name__ == "__main__":
    main()
