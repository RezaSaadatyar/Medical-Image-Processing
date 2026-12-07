# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Fixed moment/texture descriptors and additional train-fitted classifiers."""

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
from sklearn.svm import LinearSVC
from classical_models import describe_patch, classical_logits
from config import SEED, SPLIT_POLICY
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


def extended_descriptors(source, corruption=None):
    """Return aligned HOG/colour (372) plus moment/texture (13) features."""
    features = np.empty((len(source.images), 385), dtype=np.float32)
    for i, image in enumerate(source.images):
        if corruption is not None:
            image = np.asarray(apply_corruption(Image.fromarray(image), corruption))
        features[i] = np.concatenate([describe_patch(image), moment_texture(image)])
    if not np.isfinite(features).all():
        raise ValueError("Non-finite fixed descriptors.")
    return features


# ================ 02. Train-Only Additional Classical Models =================
def build_classical(name):
    if name == "extended_logistic":
        return make_pipeline(StandardScaler(), SGDClassifier(
            loss="log_loss", alpha=1e-4, max_iter=40, tol=1e-4,
            random_state=SEED))
    if name == "linear_svm":
        # Scaling and calibration are fitted inside Training folds.
        return CalibratedClassifierCV(make_pipeline(StandardScaler(),
            LinearSVC(dual=False, random_state=SEED, max_iter=2000)), cv=3)
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=80, max_depth=12,
                                      n_jobs=2, random_state=SEED)
    if name == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=80, max_depth=4, learning_rate=0.1,
                             tree_method="hist", n_jobs=2, random_state=SEED,
                             objective="multi:softprob", eval_metric="mlogloss")
    raise ValueError(f"Unknown classical model: {name}")


def fit_extended(name, x, y, checkpoint):
    model = build_classical(name)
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
    return saved["model"]
