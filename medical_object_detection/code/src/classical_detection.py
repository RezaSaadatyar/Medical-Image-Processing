# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Train a HOG sliding-window detector and compare classical localisation examples."""

import joblib
from uuid import uuid4
from core.checkpoint import experiment_signature
from core.classical_resume import fit_or_restore_estimator
import numpy as np
from PIL import Image
from skimage.feature import hog
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from detection_config import checkpoint_directory, SIZE, SEED, SCORE_FLOOR
from detection_data import read_image
from detection_evaluation import box_iou, non_maximum_suppression, prediction

# ================= 01. Fixed Sliding Windows and Descriptors =================
def sliding_windows():
    windows = []
    for width, height in ((96,96), (192,192), (288,288), (192,96), (96,192)):
        xs = sorted(set(range(0, SIZE-width+1, max(1,width//2))) | {SIZE-width})
        ys = sorted(set(range(0, SIZE-height+1, max(1,height//2))) | {SIZE-height})
        windows.extend([x, y, x+width, y+height] for y in ys for x in xs)
    return np.asarray(windows, dtype=int)

def describe(image, box):
    x1, y1, x2, y2 = box
    bounds = (int(np.floor(x1)), int(np.floor(y1)),
              int(np.ceil(x2)), int(np.ceil(y2)))
    crop = image.crop(bounds).convert("L").resize((64,64), Image.Resampling.BILINEAR)
    return hog(np.asarray(crop)/255., orientations=9, pixels_per_cell=(8,8),
               cells_per_block=(2,2), block_norm="L2-Hys").astype(np.float32)

# ====================== 02. Learn the Window Classifier ======================
def fit_classical(cache, rows, *, options=None):
    cfg=dict(options or {})
    path=checkpoint_directory(cache)/"hog_sliding.joblib"
    signature=experiment_signature({"rows":rows,"options":{k:v for k,v in cfg.items() if k!="resume_training"}})
    def fit():
        model, counts = _fit_classical(cache,rows,cfg)
        model.fit_id=uuid4().hex
        model.training_counts=counts
        tmp=path.with_suffix(".tmp")
        joblib.dump(model,tmp);tmp.replace(path)
        return model
    model=fit_or_restore_estimator(checkpoint=path,signature=signature,fit=fit,restore=joblib.load,resume=cfg.get("resume_training",False))
    return model, model.training_counts

def _fit_classical(cache, rows, cfg):
    rng = np.random.default_rng(cfg.get("seed",SEED))
    windows = sliding_windows()
    x, y = [], []
    for row in rows:
        image = read_image(cache, row)
        for box in row["boxes"]:
            x.append(describe(image, box))
            y.append(1)
        ious = np.stack([box_iou(box, windows) for box in row["boxes"]])
        negative = np.flatnonzero(ious.max(0) <= .10)
        for i in rng.choice(negative, size=min(cfg.get("negative_windows",12), len(negative)), replace=False):
            x.append(describe(image, windows[i]))
            y.append(0)
    if set(y) != {0,1}:
        raise ValueError("Window classifier requires both positive and background crops.")
    model = make_pipeline(StandardScaler(), SGDClassifier(
        loss="log_loss", alpha=cfg.get("alpha",1e-4), max_iter=cfg.get("max_iter",40), tol=cfg.get("tol",1e-4), random_state=cfg.get("seed",SEED)))
    model.fit(np.asarray(x), np.asarray(y))
    return model, {"positive_windows": sum(y), "negative_windows": len(y)-sum(y)}

def predict_classical(model, cache, rows, corruption=None):
    windows = sliding_windows()
    result = []
    for row in rows:
        image = read_image(cache, row, corruption)
        scores = model.predict_proba(np.stack([describe(image,b) for b in windows]))[:,1]
        keep = scores >= SCORE_FLOOR
        boxes, scores = windows[keep], scores[keep]
        indices = non_maximum_suppression(boxes, scores)
        result.append(prediction(row["image_id"], boxes[indices], scores[indices]))
    return result

def restore_classical(cache):
    # Only trust a model created locally by Notebook 01.
    return joblib.load(checkpoint_directory(cache) / "hog_sliding.joblib")

