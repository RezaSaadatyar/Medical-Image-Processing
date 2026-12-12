# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Classical colour and shape descriptors with Train-fitted logistic learning."""

from uuid import uuid4

import joblib
import numpy as np
from PIL import Image
from skimage.color import rgb2gray
from skimage.feature import hog
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import CLASSICAL_SETTINGS, N_CLASSES, SEED, classical_workers
from image_preprocessing import apply_corruption

# ======================== 01. Fixed Image Descriptors ========================
def describe_patch(image):
    """324 gradient features and 48 normalised RGB histogram bins."""
    rgb = np.asarray(image, dtype=np.float32) / 255.0
    if rgb.shape != (64, 64, 3):
        raise ValueError("Expected a 64-pixel RGB patch.")
    orientations = hog(rgb2gray(rgb), orientations=9,
                       pixels_per_cell=(16, 16), cells_per_block=(2, 2),
                       block_norm="L2-Hys", feature_vector=True)
    histograms = [np.histogram(rgb[..., channel], bins=16, range=(0, 1))[0]
                  / rgb[..., channel].size for channel in range(3)]
    return np.concatenate([orientations, *histograms]).astype(np.float32)

def describe_source(source, corruption=None):
    """Preserve source order; keep descriptors only in runtime memory."""
    result = np.empty((len(source.imgs), 372), dtype=np.float32)
    for i, image in enumerate(source.imgs):
        if corruption is not None:
            image = np.asarray(apply_corruption(Image.fromarray(image), corruption))
        result[i] = describe_patch(image)
    return result

# ======================= 02. Train-Only Logistic Model =======================
def fit_classical(features, labels, checkpoint, *, estimator_options=None):
    """Fit the HOG/colour pipeline with optional native estimator overrides."""
    model = make_pipeline(StandardScaler(), SGDClassifier(
        loss="log_loss", alpha=CLASSICAL_SETTINGS["alpha"],
        max_iter=CLASSICAL_SETTINGS["max_iter"], tol=CLASSICAL_SETTINGS["tol"],
        random_state=SEED, early_stopping=False, n_jobs=classical_workers()))
    if estimator_options:
        model.set_params(**estimator_options)
    model.fit(features, labels)
    if not np.array_equal(model.classes_, np.arange(N_CLASSES)):
        raise ValueError("Training classes do not match the official label order.")
    model.fit_id = uuid4().hex
    temporary = checkpoint.with_suffix(".tmp")
    joblib.dump({"model": model, "settings": CLASSICAL_SETTINGS}, temporary)
    temporary.replace(checkpoint)
    return model

def restore_classical(checkpoint):
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing locally trained classical model: {checkpoint}")
    # Only load a checkpoint produced by this study in trusted local storage.
    saved = joblib.load(checkpoint)
    if saved["settings"] != CLASSICAL_SETTINGS:
        raise ValueError("Classical checkpoint configuration differs.")
    return saved["model"]

def classical_logits(model, features):
    if not np.array_equal(model.classes_, np.arange(N_CLASSES)):
        raise ValueError("Unexpected classifier label order.")
    # Log probabilities are equivalent to softmax logits up to a row constant.
    return np.log(np.clip(model.predict_proba(features), 1e-12, 1.0))
