# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Fixed moment/texture descriptors and additional train-fitted classifiers."""

from importlib.metadata import version
from inspect import getsource
from json import loads
from uuid import uuid4

import joblib
import numpy as np
from PIL import Image
from skimage.color import rgb2gray
from skimage.feature import graycomatrix, graycoprops
from skimage.measure import moments_central, moments_normalized, moments_hu
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from classical_models import describe_patch, classical_logits
from config import SEED, SPLIT_POLICY, classical_workers
from image_preprocessing import apply_corruption


# =================== 01. Fixed Moment and Texture Features ===================
def moment_texture(image):
    """Return seven Hu moments and six averaged GLCM properties."""
    grey = rgb2gray(np.asarray(image, dtype=np.float32) / 255.0)
    mass = grey.sum()
    if mass <= 0:
        hu = np.zeros(7)
    else:
        yy, xx = np.indices(grey.shape)
        centre = ((grey * yy).sum() / mass, (grey * xx).sum() / mass)
        hu = moments_hu(moments_normalized(
            moments_central(grey, center=centre, order=3), order=3))
    hu = np.sign(hu) * np.log1p(np.abs(hu) * 1e6)
    levels = np.minimum((grey * 16).astype(np.uint8), 15)
    glcm = graycomatrix(levels, distances=[1], angles=[0, np.pi/2],
                       levels=16, symmetric=True, normed=True)
    texture = [graycoprops(glcm, key).mean() for key in
               ("contrast", "dissimilarity", "homogeneity", "ASM",
                "energy", "correlation")]
    return np.asarray([*hu, *texture], dtype=np.float32)


def _descriptor_block(images, start, stop, corruption):
    block = np.empty((stop - start, 385), dtype=np.float32)
    for i, image in enumerate(images[start:stop]):
        if corruption is not None:
            image = np.asarray(apply_corruption(Image.fromarray(image), corruption))
        block[i] = np.concatenate([describe_patch(image), moment_texture(image)])
    return block


def _compute_extended(images, corruption, workers, signature=None):
    """Calculate ordered feature blocks, sharing the input across workers."""
    bounds = [(i, min(i + 256, len(images))) for i in range(0, len(images), 256)]
    if workers == 1:
        blocks = [_descriptor_block(images, start, stop, corruption)
                  for start, stop in bounds]
    else:
        # Memory-map large arrays and limit worker thread pools.
        with joblib.parallel_backend("loky", inner_max_num_threads=1):
            blocks = joblib.Parallel(n_jobs=workers, max_nbytes="1M",
                                     mmap_mode="r", pre_dispatch="2*n_jobs")(
                joblib.delayed(_descriptor_block)(images, start, stop, corruption)
                for start, stop in bounds)
    features = np.concatenate(blocks, axis=0)
    if not np.isfinite(features).all():
        raise ValueError("Non-finite fixed descriptors.")
    return features


def extended_descriptors(source, corruption=None, *, workers=None, cache_dir=None):
    """Return aligned HOG/colour (372) plus moment/texture (13) features.

    Cache clean features only when requested, using ordered image pixels,
    descriptor source and dependency versions rather than split names.
    """
    workers = classical_workers() if workers is None else max(1, int(workers))
    images = source.imgs
    if cache_dir is None or corruption is not None:
        return _compute_extended(images, corruption, workers)
    signature = (getsource(describe_patch), getsource(moment_texture),
                 getsource(_descriptor_block),
                 tuple((p, version(p)) for p in ("numpy", "scipy", "scikit-image")))
    cached = joblib.Memory(location=cache_dir, verbose=0).cache(
        _compute_extended, ignore=["workers"])
    if cached.check_call_in_cache(images, None, workers, signature):
        print("Reusing cached descriptors.", flush=True)
    else:
        print(f"Extracting descriptors with {workers} CPU worker(s).", flush=True)
    return cached(images, None, workers, signature)


# ================ 02. Train-Only Additional Classical Models =================
def xgboost_device():
    """Select CUDA when both the runtime and XGBoost build support it."""
    import torch
    from xgboost import build_info
    return "cuda" if torch.cuda.is_available() and build_info().get("USE_CUDA", False) else "cpu"


def fitted_device(model):
    """Report the XGBoost booster device after fitting, otherwise CPU."""
    if hasattr(model, "get_booster"):
        configuration = loads(model.get_booster().save_config())
        return configuration["learner"]["generic_param"]["device"]
    return "cpu"


def build_classical(name):
    if name == "extended_logistic":
        return make_pipeline(StandardScaler(), SGDClassifier(
            loss="log_loss", alpha=1e-4, max_iter=40, tol=1e-4,
            random_state=SEED, n_jobs=classical_workers()))
    if name == "linear_svm":
        # Scaling and calibration are fitted inside Training folds.
        estimator = make_pipeline(StandardScaler(), SGDClassifier(
            loss="squared_hinge", penalty="l2", alpha=1e-4,
            max_iter=1000, tol=1e-3, random_state=SEED))
        return CalibratedClassifierCV(estimator, method="sigmoid", cv=3,
                                      n_jobs=min(3, classical_workers()))
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=80, max_depth=12,
                                      n_jobs=classical_workers(), random_state=SEED)
    if name == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=80, max_depth=4, learning_rate=0.1,
                             tree_method="hist", device=xgboost_device(),
                             n_jobs=classical_workers(), random_state=SEED,
                             objective="multi:softprob", eval_metric="mlogloss")
    raise ValueError(f"Unknown classical model: {name}")


def fit_extended(name, x, y, checkpoint, *, estimator_options=None):
    """Fit one classical estimator with optional native parameter overrides."""
    model = build_classical(name)
    if estimator_options:
        model.set_params(**estimator_options)
    model.fit(x, y)
    classical_logits(model, x[:1])
    model.fit_id = uuid4().hex
    temp = checkpoint.with_suffix(".tmp")
    joblib.dump({"name": name, "split_policy": SPLIT_POLICY, "model": model}, temp)
    temp.replace(checkpoint)
    return model


def restore_extended(name, checkpoint):
    """Load a locally trained classical estimator, never an untrusted pickle."""
    saved = joblib.load(checkpoint)
    if saved["name"] != name or saved.get("split_policy") != SPLIT_POLICY:
        raise ValueError("Classical checkpoint identity differs from this protocol.")
    model = saved["model"]
    if name == "xgboost":
        model.set_params(device=xgboost_device(), n_jobs=classical_workers())
    return model
