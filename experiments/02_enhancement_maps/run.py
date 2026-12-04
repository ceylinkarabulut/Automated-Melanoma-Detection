"""Enhancement Maps: PCA, BRI, SAT haritalarıyla görüntü iyileştirme deneyleri.

Kullanım:
    python run.py                     # PCA×BRI×SAT (varsayılan)
    python run.py --maps pca,bri      # Sadece PCA ve BRI
    python run.py --maps none         # Haritasız (kontrol grubu)
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from datetime import datetime
import numpy as np

from experiments.shared import (
    config, load_data, tune_and_evaluate, save_result, l2,
)
from feature_extraction import build_model, build_preprocess, extract_features
from main import load_image_and_mask, source_image_ids, flatten_patch_features
from patch_enhancement import compute_pca_map, compute_bri_map, compute_sat_map, enhance_patch
from preprocessing import preprocess_image, extract_patches


MAP_BUILDERS = {
    "pca": compute_pca_map,
    "bri": compute_bri_map,
    "sat": compute_sat_map,
}


def extract_patch_features(triples, maps_tuple, model, preprocess_fn, feature_dim):
    """Patch-based feature extraction with enhancement maps."""
    maps_str = "_".join(maps_tuple) if maps_tuple else "nomap"
    cache_dir = config.CACHE_DIR
    os.makedirs(cache_dir, exist_ok=True)

    all_features = []
    for image_path, mask_path, _ in triples:
        image_id = os.path.splitext(os.path.basename(image_path))[0]
        cache_path = os.path.join(cache_dir, f"{image_id}__{maps_str}__{config.FEATURE_LAYER}.npy")

        if os.path.exists(cache_path):
            all_features.append(np.load(cache_path))
            continue

        image, mask = load_image_and_mask(image_path, mask_path)
        processed = preprocess_image(image, mask)
        patches = extract_patches(processed, mask)

        patch_feats = []
        for patch in patches:
            maps = [MAP_BUILDERS[m](patch) for m in maps_tuple]
            enhanced = enhance_patch(patch, maps)
            feat = extract_features([enhanced], model, preprocess_fn, 1, feature_dim)
            patch_feats.append(feat[0])

        feat_array = np.array(patch_feats) if patch_feats else np.empty((0, feature_dim))
        np.save(cache_path, feat_array)
        all_features.append(feat_array)

    X = np.array([f.mean(axis=0) if len(f) else np.zeros(feature_dim) for f in all_features])
    return l2(X)


def main():
    maps_str = "pca,bri,sat"
    for i, arg in enumerate(sys.argv):
        if arg == "--maps" and i + 1 < len(sys.argv):
            maps_str = sys.argv[i + 1]

    maps_tuple = tuple(maps_str.split(",")) if maps_str != "none" else ()

    print(f"\n{'='*60}")
    print(f"Enhancement Maps: {maps_tuple if maps_tuple else '(none)'}")
    print(f"{'='*60}\n")

    train_data, test_data, y_train, y_test, groups = load_data()

    model, preprocess_fn = build_model(), build_preprocess()

    print("Train feature'ları çıkarılıyor...")
    X_train = extract_patch_features(train_data, maps_tuple, model, preprocess_fn, config.FEATURE_DIM)
    print("Test feature'ları çıkarılıyor...")
    X_test = extract_patch_features(test_data, maps_tuple, model, preprocess_fn, config.FEATURE_DIM)

    print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")

    metrics, threshold_metrics, svm_params, cv_score, threshold = \
        tune_and_evaluate(X_train, X_test, y_train, y_test, groups)

    results_dir = os.path.join(os.path.dirname(__file__), "results")
    maps_tag = "_".join(maps_tuple) if maps_tuple else "nomap"
    filename = f"{datetime.now():%Y%m%d_%H%M%S}__enhancement__{maps_tag}.json"

    save_result({
        "time": datetime.now().isoformat(timespec="seconds"),
        "enhancement_maps": list(maps_tuple),
        "feature_dim": int(X_train.shape[1]),
        "svm_params": svm_params,
        "svm_cv_score": cv_score,
        "metrics": metrics,
        "threshold": threshold,
        "metrics_tuned_threshold": threshold_metrics,
    }, results_dir, filename)


if __name__ == "__main__":
    main()
