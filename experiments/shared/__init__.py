"""Ortak modüller: root'taki dosyalardan re-export.

Her deney klasöründeki run.py şu şekilde kullanır:
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
    from experiments.shared import config, load_data, tune_and_evaluate
"""

import os
import sys

_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _root not in sys.path:
    sys.path.insert(0, _root)

try:
    import config
    from dataset import load_split
    from augmentation import balance_train_set
    from classifier import tune_svm, tune_threshold, predict
    from evaluation import compute_metrics
    from baseline import crop_lesion, load_image_and_mask, source_image_ids, l2
except ImportError as e:
    raise ImportError(f"Root modul yuklenemedi: {e} - Deneyleri repo root'undan calistirin") from e

import numpy as np
import torch


def load_data():
    """Train ve test verilerini yükle, augmentation uygula.
    Returns: (train_data, test_data, y_train, y_test, groups)"""
    train_data = load_split(config.TRAIN_CSV, config.TRAIN_IMAGE_DIR, config.TRAIN_MASK_DIR)
    test_data = load_split(config.TEST_CSV, config.TEST_IMAGE_DIR, config.TEST_MASK_DIR)
    os.makedirs(config.AUG_DIR, exist_ok=True)
    train_data = balance_train_set(train_data, config.AUG_DIR, config.SEED)
    y_train = np.array([label for _, _, label in train_data])
    y_test = np.array([label for _, _, label in test_data])
    groups = source_image_ids(train_data)
    return train_data, test_data, y_train, y_test, groups


def tune_and_evaluate(X_train, X_test, y_train, y_test, groups):
    """SVM grid search + threshold tuning + evaluation.
    Returns: (metrics, threshold_metrics, svm_params, cv_score, threshold)"""
    svm_model, svm_params, cv_score = tune_svm(
        X_train, y_train, groups, config.SVM_C_GRID, config.SVM_GAMMA_GRID,
        config.SVM_CV_FOLDS, config.SVM_CV_SCORING, config.SEED
    )
    print(f"En iyi SVM: {svm_params} (CV {config.SVM_CV_SCORING} = {cv_score:.4f})")

    y_pred, y_scores = predict(svm_model, X_test)
    metrics = compute_metrics(y_test, y_pred, y_scores)
    print(f"Sonuçlar: {metrics}")

    threshold = threshold_metrics = None
    if config.TUNE_THRESHOLD:
        threshold, oof_score = tune_threshold(
            X_train, y_train, groups, svm_params["C"], svm_params["gamma"],
            config.SVM_CV_FOLDS, config.SEED
        )
        y_pred_t = (svm_model.decision_function(X_test) >= threshold).astype(int)
        threshold_metrics = compute_metrics(y_test, y_pred_t, y_scores)
        print(f"Eşik {threshold:.4f} (OOF bal_acc = {oof_score:.4f}): {threshold_metrics}")

    return metrics, threshold_metrics, svm_params, cv_score, threshold


def save_result(result, results_dir, filename):
    """Sonuç JSON'ını kaydet."""
    import json
    os.makedirs(results_dir, exist_ok=True)
    path = os.path.join(results_dir, filename)
    with open(path, "w") as f:
        json.dump(result, f, indent=2, default=str)
    print(f"Sonuçlar kaydedildi: {path}")
    return path
