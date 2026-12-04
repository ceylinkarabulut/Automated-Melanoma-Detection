"""Modern backbone'larla frozen feature extraction + SVM.

Kullanım:
    python modern_backbones.py                          # varsayılan: dinov2_vitl14
    python modern_backbones.py vit_large_patch14_dinov2
    python modern_backbones.py swin_v2_b
    python modern_backbones.py convnextv2_base
    python modern_backbones.py vit_large_patch16_224

Desteklenen backbone'lar (timm model isimleri):
    DINOv2 : dinov2_vitl14, dinov2_vitb14, dinov2_vitg14
    ViT    : vit_large_patch16_224.augreg_in21k_ft_in1k, vit_base_patch16_224.augreg_in21k
    Swin   : swinv2_base_window12to16_192to256.ms_in22k_ft_in1k, swin_base_patch4_window7_224.ms_in22k_ft_in1k
    ConvNeXt: convnextv2_base.fcmae_ft_in22k_in1k, convnext_base.fb_in22k_ft_in1k
    EfficientNet: tf_efficientnetv2_m.in21k_ft_in1k

Her backbone'dan frozen feature çıkarılır, L2-normalize edilir, SVM ile sınıflandırılır.
Sonuçlar results/ altına JSON olarak kaydedilir.
"""

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import cv2
import numpy as np
import torch

import config
from augmentation import balance_train_set
from classifier import tune_svm, tune_threshold, predict
from dataset import load_split
from evaluation import compute_metrics
from baseline import crop_lesion, load_image_and_mask, source_image_ids, l2

BACKBONES = {
    # DINOv2 (self-supervised, very strong for transfer)
    "vit_large_patch14_dinov2": {"dim": 1024, "input_size": 518},
    "vit_base_patch14_dinov2": {"dim": 768, "input_size": 518},
    "vit_giant_patch14_dinov2": {"dim": 1536, "input_size": 518},

    # ViT (ImageNet-21k pretrained)
    "vit_large_patch16_224.augreg_in21k_ft_in1k": {"dim": 1024, "input_size": 224},
    "vit_base_patch16_224.augreg_in21k": {"dim": 768, "input_size": 224},

    # Swin Transformer V2
    "swinv2_base_window12to16_192to256": {"dim": 1024, "input_size": 256},
    "swin_base_patch4_window7_224.ms_in22k_ft_in1k": {"dim": 1024, "input_size": 224},

    # ConvNeXt V2
    "convnextv2_base": {"dim": 1024, "input_size": 224},
    "convnext_base.fb_in22k_ft_in1k": {"dim": 1024, "input_size": 224},

    # EfficientNet V2
    "tf_efficientnetv2_m.in21k_ft_in1k": {"dim": 1280, "input_size": 480},

    # ResNet-101 (mevcut baseline ile karşılaştırma)
    "resnet101.tv_in1k": {"dim": 2048, "input_size": 224},

    # PanDerm (dermoskopi-spesifik self-supervised)
    "panderm_large": {"dim": 1024, "input_size": 224},

    # MONET (dermatoloji CLIP – open_clip)
    "monet": {"dim": 768, "input_size": 224},

    # DINOv2 reg4 variant
    "vit_large_patch14_reg4_dinov2": {"dim": 1024, "input_size": 518},

    # EVA-02
    "eva02_large_patch14_224": {"dim": 1024, "input_size": 224},
}


def build_timm_model(name):
    """timm modeli yükler, sınıflandırma kafası kaldırılmış, frozen.
    Returns: (model, feature_dim, input_size, transform)"""
    import timm
    from timm.data import resolve_data_config
    from timm.data.transforms_factory import create_transform

    model = timm.create_model(name, pretrained=True, num_classes=0)
    model.eval()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    for p in model.parameters():
        p.requires_grad_(False)

    data_config = resolve_data_config(model=model)
    transform = create_transform(**data_config, is_training=False)

    input_size = data_config["input_size"][-1]
    with torch.no_grad():
        dummy = torch.randn(1, 3, input_size, input_size).to(device)
        dim = model(dummy).shape[1]
    print(f"Model: {name}, dim: {dim}, input_size: {input_size}, device: {device}")
    return model, dim, input_size, transform


PANDERM_CHECKPOINT = os.path.join("panderm_weights", "panderm_ll_data6_checkpoint-499.pth")


def build_panderm_model():
    """PanDerm Large (ViT-L/16, dermoskopi-spesifik self-supervised) yükler.
    Returns: (model, feature_dim, input_size, transform)"""
    import sys
    import importlib.util
    from functools import partial
    import torch.nn as nn

    mod_name = "panderm_modeling"
    spec = importlib.util.spec_from_file_location(
        mod_name, os.path.join("panderm_repo", "classification", "models", "modeling_finetune.py"))
    panderm_mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = panderm_mod
    spec.loader.exec_module(panderm_mod)
    VisionTransformer = panderm_mod.VisionTransformer
    from torchvision import transforms

    model = VisionTransformer(
        patch_size=16, embed_dim=1024, depth=24, num_heads=16, mlp_ratio=4, qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6))

    state_dict = torch.load(PANDERM_CHECKPOINT, map_location="cpu", weights_only=True)
    state_dict = {k.replace("encoder.", ""): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict, strict=False)
    model.head = nn.Identity()
    model.eval()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    for p in model.parameters():
        p.requires_grad_(False)

    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.228, 0.224, 0.225)),
    ])

    dim, input_size = 1024, 224
    print(f"Model: PanDerm Large (ViT-L/16), dim: {dim}, input_size: {input_size}, device: {device}")
    return model, dim, input_size, transform


def build_monet_model():
    """MONET (dermatology CLIP) yükler via transformers.
    Returns: (model, feature_dim, input_size, transform)"""
    from transformers import CLIPModel, CLIPProcessor
    from torchvision import transforms

    clip_model = CLIPModel.from_pretrained("suinleelab/monet")
    clip_model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clip_model.to(device)
    for p in clip_model.parameters():
        p.requires_grad_(False)

    vision_model = clip_model.vision_model

    class VisionWrapper(torch.nn.Module):
        def __init__(self, vm):
            super().__init__()
            self.vm = vm
        def forward(self, x):
            out = self.vm(pixel_values=x)
            return out.pooler_output

    wrapper = VisionWrapper(vision_model).to(device)
    wrapper.eval()

    processor = CLIPProcessor.from_pretrained("suinleelab/monet")
    img_mean = processor.image_processor.image_mean
    img_std = processor.image_processor.image_std
    img_size = processor.image_processor.size.get("shortest_edge", 224)

    transform = transforms.Compose([
        transforms.Resize(img_size),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=img_mean, std=img_std),
    ])

    dim = clip_model.config.vision_config.hidden_size
    print(f"Model: MONET (dermatology CLIP), dim: {dim}, input_size: {img_size}, device: {device}")
    return wrapper, dim, img_size, transform


def apply_color_constancy(img_bgr, power=6, gamma=None):
    """Shades of Gray color constancy (Finlayson, 2004)."""
    img = img_bgr.astype(np.float32)
    if gamma is not None:
        img = np.power(img / 255.0, gamma) * 255.0
    img_p = np.power(img, power)
    mean_p = img_p.reshape(-1, 3).mean(axis=0)
    illum = np.power(mean_p, 1.0 / power)
    illum = illum / np.linalg.norm(illum) * np.sqrt(3)
    corrected = np.clip(img / illum[np.newaxis, np.newaxis, :], 0, 255)
    return corrected.astype(np.uint8)


def apply_bri_soft(img_bgr, alpha=0.5):
    """BRI soft blend: alfa-karışımı renk sabitleme ile orijinal."""
    cc = apply_color_constancy(img_bgr).astype(np.float32)
    orig = img_bgr.astype(np.float32)
    blended = np.clip(alpha * cc + (1 - alpha) * orig, 0, 255)
    return blended.astype(np.uint8)


@torch.no_grad()
def extract_batch(images_bgr, model, transform, dim, batch_size=32):
    """BGR numpy görüntülerden batch'li feature çıkarma."""
    device = next(model.parameters()).device
    from PIL import Image

    all_feats = []
    for i in range(0, len(images_bgr), batch_size):
        chunk = images_bgr[i:i + batch_size]
        tensors = []
        for img in chunk:
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            tensors.append(transform(pil_img))
        batch = torch.stack(tensors).to(device)
        feats = model(batch)
        all_feats.append(feats.cpu().numpy())

    return np.concatenate(all_feats, axis=0) if all_feats else np.empty((0, dim), dtype=np.float32)


def dihedral_variants(img):
    """8 dihedral varyant (4 rotasyon x 2 yansıtma)."""
    variants = []
    for flip in (img, cv2.flip(img, 1)):
        for k in range(4):
            variants.append(np.ascontiguousarray(np.rot90(flip, k)))
    return variants


def extract_global_features(triples, model, transform, dim, input_size, tta=False,
                             preprocess=None, batch_size=32, workers=8):
    """Her görüntüden lezyon crop -> frozen backbone -> feature vektörü.
    TTA: 8 dihedral varyantın ortalaması.
    preprocess: None, 'color_constancy', veya 'bri_soft'."""

    cache_dir = os.path.join(config.CACHE_DIR, "modern")
    crop_dir = os.path.join(config.CACHE_DIR, "crops")
    os.makedirs(cache_dir, exist_ok=True)
    os.makedirs(crop_dir, exist_ok=True)

    backbone_tag = model.__class__.__name__
    if hasattr(model, "pretrained_cfg"):
        backbone_tag = model.pretrained_cfg.get("architecture", backbone_tag)

    def cache_name(image_id):
        tta_tag = "tta" if tta else "single"
        pp_tag = f"_{preprocess}" if preprocess else ""
        return f"{image_id}__{backbone_tag}__{input_size}__{tta_tag}{pp_tag}.npy"

    cache_paths = [os.path.join(cache_dir, cache_name(os.path.splitext(os.path.basename(p))[0]))
                   for p, _, _ in triples]
    missing = [i for i, cp in enumerate(cache_paths) if not os.path.exists(cp)]

    if missing:
        print(f"  {len(missing)}/{len(triples)} görüntü hesaplanacak...")

    preprocess_fn = None
    if preprocess == "color_constancy":
        preprocess_fn = apply_color_constancy
    elif preprocess == "bri_soft":
        preprocess_fn = apply_bri_soft

    def make_crop(idx):
        image_path, mask_path, _ = triples[idx]
        image_id = os.path.splitext(os.path.basename(image_path))[0]
        pp_suffix = f"_{preprocess}" if preprocess else ""
        crop_path = os.path.join(crop_dir, f"{image_id}__{input_size}{pp_suffix}.png")
        crop = cv2.imread(crop_path) if os.path.exists(crop_path) else None
        if crop is None:
            image, mask = load_image_and_mask(image_path, mask_path)
            if preprocess_fn:
                image = preprocess_fn(image)
            crop = crop_lesion(image, mask, input_size)
            cv2.imwrite(crop_path, crop)
        return crop

    chunk_size = batch_size
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(missing), chunk_size):
            idx_chunk = missing[start:start + chunk_size]
            crops = list(pool.map(make_crop, idx_chunk))

            n_var = 8 if tta else 1
            batch_imgs = []
            for c in crops:
                batch_imgs.extend(dihedral_variants(c) if tta else [c])

            feats = extract_batch(batch_imgs, model, transform, dim, batch_size)
            feats = feats.reshape(len(idx_chunk), n_var, -1).mean(axis=1)

            for i, f in zip(idx_chunk, feats):
                np.save(cache_paths[i], f)

            if start % (chunk_size * 10) == 0 and start > 0:
                print(f"    {start + len(idx_chunk)}/{len(missing)} tamamlandı")

    features = np.array([np.load(cp) for cp in cache_paths])
    return features


def run_experiment(backbone_name, tta=False, preprocess=None):
    """Tek bir backbone ile tam deney: feature extraction + SVM + evaluation."""
    print(f"\n{'='*60}")
    print(f"Backbone: {backbone_name}")
    print(f"TTA: {tta}")
    if preprocess:
        print(f"Preprocess: {preprocess}")
    print(f"{'='*60}\n")

    # Veri yükle
    train_data = load_split(config.TRAIN_CSV, config.TRAIN_IMAGE_DIR, config.TRAIN_MASK_DIR)
    test_data = load_split(config.TEST_CSV, config.TEST_IMAGE_DIR, config.TEST_MASK_DIR)
    os.makedirs(config.AUG_DIR, exist_ok=True)
    train_data = balance_train_set(train_data, config.AUG_DIR, config.SEED)
    y_train = np.array([label for _, _, label in train_data])
    y_test = np.array([label for _, _, label in test_data])

    # Model yükle
    if backbone_name == "panderm_large":
        model, dim, input_size, transform = build_panderm_model()
    elif backbone_name == "monet":
        model, dim, input_size, transform = build_monet_model()
    else:
        model, dim, input_size, transform = build_timm_model(backbone_name)

    # Feature çıkarma
    print("Train feature'ları çıkarılıyor...")
    X_train = l2(extract_global_features(train_data, model, transform, dim, input_size,
                                          tta=tta, preprocess=preprocess))
    print("Test feature'ları çıkarılıyor...")
    X_test = l2(extract_global_features(test_data, model, transform, dim, input_size,
                                         tta=tta, preprocess=preprocess))

    print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")

    # GPU belleğini serbest bırak
    del model
    torch.cuda.empty_cache()

    # SVM
    groups = source_image_ids(train_data)
    svm_model, svm_params, cv_score = tune_svm(
        X_train, y_train, groups, config.SVM_C_GRID, config.SVM_GAMMA_GRID,
        config.SVM_CV_FOLDS, config.SVM_CV_SCORING, config.SEED
    )
    print(f"En iyi SVM: {svm_params} (CV {config.SVM_CV_SCORING} = {cv_score:.4f})")

    y_pred, y_scores = predict(svm_model, X_test)
    metrics = compute_metrics(y_test, y_pred, y_scores)
    print(f"Sonuçlar: {metrics}")

    # Eşik ayarı
    threshold = threshold_metrics = None
    if config.TUNE_THRESHOLD:
        threshold, oof_score = tune_threshold(X_train, y_train, groups, svm_params["C"], svm_params["gamma"],
                                              config.SVM_CV_FOLDS, config.SEED)
        y_pred_t = (svm_model.decision_function(X_test) >= threshold).astype(int)
        threshold_metrics = compute_metrics(y_test, y_pred_t, y_scores)
        print(f"Eşik {threshold:.4f} (OOF bal_acc = {oof_score:.4f}): {threshold_metrics}")

    # Sonuçları kaydet
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    tta_tag = "tta" if tta else "single"
    pp_tag = f"_{preprocess}" if preprocess else ""
    safe_name = backbone_name.replace("/", "_").replace(".", "_")
    path = os.path.join(config.RESULTS_DIR,
                        f"{datetime.now():%Y%m%d_%H%M%S}__modern_{safe_name}__{tta_tag}{pp_tag}.json")
    result = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "backbone": backbone_name,
        "tta": tta,
        "preprocess": preprocess,
        "feature_dim": int(X_train.shape[1]),
        "svm_params": svm_params,
        "svm_cv_scoring": config.SVM_CV_SCORING,
        "svm_cv_score": cv_score,
        "metrics": metrics,
        "threshold": threshold,
        "metrics_tuned_threshold": threshold_metrics,
    }
    with open(path, "w") as f:
        json.dump(result, f, indent=2, default=str)
    print(f"Sonuçlar kaydedildi: {path}")

    return result


def run_all():
    """Tüm backbone'ları sırayla dener, özet tablo yazdırır."""
    results = []
    for name in BACKBONES:
        try:
            r = run_experiment(name, tta=False)
            results.append(r)
        except Exception as e:
            print(f"HATA ({name}): {e}")
            results.append({"backbone": name, "error": str(e)})

    print("\n\n" + "=" * 80)
    print("ÖZET TABLO")
    print("=" * 80)
    print(f"{'Backbone':<55} {'AUC':>6} {'SENS':>6} {'SPEC':>6} {'ACC':>6}")
    print("-" * 80)
    for r in results:
        if "error" in r:
            print(f"{r['backbone']:<55} HATA: {r['error'][:30]}")
        else:
            m = r.get("metrics_tuned_threshold") or r["metrics"]
            print(f"{r['backbone']:<55} {m['auc']:.3f}  {m['sensitivity']:.3f}  {m['specificity']:.3f}  {m['accuracy']:.3f}")

    summary_path = os.path.join(config.RESULTS_DIR, f"{datetime.now():%Y%m%d_%H%M%S}__modern_summary.json")
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nÖzet kaydedildi: {summary_path}")


def run_fusion(backbone_names, tta=False):
    """Birden fazla backbone'un feature'larını birleştirip SVM ile sınıflandırır."""
    print(f"\n{'='*60}")
    print(f"FUSION: {' + '.join(backbone_names)}")
    print(f"TTA: {tta}")
    print(f"{'='*60}\n")

    train_data = load_split(config.TRAIN_CSV, config.TRAIN_IMAGE_DIR, config.TRAIN_MASK_DIR)
    test_data = load_split(config.TEST_CSV, config.TEST_IMAGE_DIR, config.TEST_MASK_DIR)
    os.makedirs(config.AUG_DIR, exist_ok=True)
    train_data = balance_train_set(train_data, config.AUG_DIR, config.SEED)
    y_train = np.array([label for _, _, label in train_data])
    y_test = np.array([label for _, _, label in test_data])

    all_X_train, all_X_test = [], []
    for name in backbone_names:
        if name == "panderm_large":
            model, dim, input_size, transform = build_panderm_model()
        else:
            model, dim, input_size, transform = build_timm_model(name)
        X_tr = l2(extract_global_features(train_data, model, transform, dim, input_size, tta=tta))
        X_te = l2(extract_global_features(test_data, model, transform, dim, input_size, tta=tta))
        all_X_train.append(X_tr)
        all_X_test.append(X_te)
        del model
        torch.cuda.empty_cache()

    X_train = l2(np.concatenate(all_X_train, axis=1))
    X_test = l2(np.concatenate(all_X_test, axis=1))
    print(f"Fusion X_train: {X_train.shape}, X_test: {X_test.shape}")

    groups = source_image_ids(train_data)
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
        threshold, oof_score = tune_threshold(X_train, y_train, groups, svm_params["C"], svm_params["gamma"],
                                              config.SVM_CV_FOLDS, config.SEED)
        y_pred_t = (svm_model.decision_function(X_test) >= threshold).astype(int)
        threshold_metrics = compute_metrics(y_test, y_pred_t, y_scores)
        print(f"Eşik {threshold:.4f} (OOF bal_acc = {oof_score:.4f}): {threshold_metrics}")

    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    tta_tag = "tta" if tta else "single"
    safe_names = "__".join(n.replace("/", "_").replace(".", "_") for n in backbone_names)
    path = os.path.join(config.RESULTS_DIR,
                        f"{datetime.now():%Y%m%d_%H%M%S}__fusion_{safe_names}__{tta_tag}.json")
    result = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "backbones": backbone_names,
        "tta": tta,
        "feature_dim": int(X_train.shape[1]),
        "svm_params": svm_params,
        "svm_cv_scoring": config.SVM_CV_SCORING,
        "svm_cv_score": cv_score,
        "metrics": metrics,
        "threshold": threshold,
        "metrics_tuned_threshold": threshold_metrics,
    }
    with open(path, "w") as f:
        json.dump(result, f, indent=2, default=str)
    print(f"Sonuçlar kaydedildi: {path}")
    return result


def run_mlp_experiment(backbone_name, tta=False):
    """Backbone features + MLP classifier (SVM yerine)."""
    from sklearn.neural_network import MLPClassifier
    from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline

    print(f"\n{'='*60}")
    print(f"MLP: {backbone_name}")
    print(f"{'='*60}\n")

    train_data = load_split(config.TRAIN_CSV, config.TRAIN_IMAGE_DIR, config.TRAIN_MASK_DIR)
    test_data = load_split(config.TEST_CSV, config.TEST_IMAGE_DIR, config.TEST_MASK_DIR)
    os.makedirs(config.AUG_DIR, exist_ok=True)
    train_data = balance_train_set(train_data, config.AUG_DIR, config.SEED)
    y_train = np.array([label for _, _, label in train_data])
    y_test = np.array([label for _, _, label in test_data])

    if backbone_name == "panderm_large":
        model, dim, input_size, transform = build_panderm_model()
    else:
        model, dim, input_size, transform = build_timm_model(backbone_name)

    X_train = l2(extract_global_features(train_data, model, transform, dim, input_size, tta=tta))
    X_test = l2(extract_global_features(test_data, model, transform, dim, input_size, tta=tta))
    del model
    torch.cuda.empty_cache()

    groups = source_image_ids(train_data)

    best_score, best_cfg = 0, None
    for hidden in [(256,), (512,), (256, 128), (512, 256)]:
        for lr in [1e-3, 1e-4]:
            pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("mlp", MLPClassifier(hidden_layer_sizes=hidden, learning_rate_init=lr,
                                      max_iter=500, early_stopping=True, random_state=config.SEED))
            ])
            cv = StratifiedGroupKFold(n_splits=config.SVM_CV_FOLDS)
            scores = cross_val_score(pipe, X_train, y_train, groups=groups,
                                     scoring="balanced_accuracy", cv=cv)
            mean_score = scores.mean()
            print(f"  hidden={hidden}, lr={lr}: bal_acc={mean_score:.4f}")
            if mean_score > best_score:
                best_score = mean_score
                best_cfg = {"hidden": hidden, "lr": lr}

    print(f"En iyi MLP: {best_cfg} (CV bal_acc = {best_score:.4f})")

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPClassifier(hidden_layer_sizes=best_cfg["hidden"], learning_rate_init=best_cfg["lr"],
                              max_iter=500, early_stopping=True, random_state=config.SEED))
    ])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    y_scores = pipe.predict_proba(X_test)[:, 1]
    metrics = compute_metrics(y_test, y_pred, y_scores)
    print(f"Sonuçlar: {metrics}")

    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    tta_tag = "tta" if tta else "single"
    safe_name = backbone_name.replace("/", "_").replace(".", "_")
    path = os.path.join(config.RESULTS_DIR,
                        f"{datetime.now():%Y%m%d_%H%M%S}__mlp_{safe_name}__{tta_tag}.json")
    result = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "backbone": backbone_name,
        "classifier": "MLP",
        "tta": tta,
        "mlp_config": best_cfg,
        "mlp_cv_score": best_score,
        "metrics": metrics,
    }
    with open(path, "w") as f:
        json.dump(result, f, indent=2, default=str)
    print(f"Sonuçlar kaydedildi: {path}")
    return result


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] == "all":
        run_all()
    elif sys.argv[1] == "fusion":
        names = sys.argv[2].split(",")
        tta = "--tta" in sys.argv
        run_fusion(names, tta=tta)
    elif sys.argv[1] == "mlp":
        backbone = sys.argv[2]
        tta = "--tta" in sys.argv
        run_mlp_experiment(backbone, tta=tta)
    else:
        backbone = sys.argv[1]
        tta = "--tta" in sys.argv
        preprocess = None
        for i, arg in enumerate(sys.argv):
            if arg == "--preprocess" and i + 1 < len(sys.argv):
                preprocess = sys.argv[i + 1]
        run_experiment(backbone, tta=tta, preprocess=preprocess)
