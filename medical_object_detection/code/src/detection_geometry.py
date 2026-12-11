# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Detection coordinates, mask provenance and one-to-one error diagnostics."""

import numpy as np
from scipy.ndimage import label

from detection_evaluation import box_iou


# ====================== 01. Coordinate and Mask Geometry =====================
def mask_to_boxes(mask, components=False):
    """Convert a 2D binary mask to half-open xyxy edges.

    Default: one union box. Optional 8-connected components are region
    proxies, not verified lesion instances. Empty masks yield (0, 4).
    """
    mask = np.asarray(mask)
    if mask.ndim != 2 or not np.isin(mask, (0, 1)).all():
        raise ValueError("Expected a 2D binary mask.")
    labelled, n = (label(mask, structure=np.ones((3, 3), int))
                   if components else (mask.astype(int), int(mask.any())))
    boxes = []
    for i in range(1, n + 1):
        y, x = np.where(labelled == i)
        boxes.append([x.min(), y.min(), x.max() + 1, y.max() + 1])
    return np.asarray(boxes, dtype=float).reshape(-1, 4)


def scale_boxes(boxes, source_hw, target_hw, horizontal_flip=False):
    """Scale half-open xyxy edges; image shapes use height, width order."""
    h, w = map(float, source_hw)
    H, W = map(float, target_hw)
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4).copy()
    if min(h, w, H, W) <= 0 or not np.isfinite(boxes).all():
        raise ValueError("Invalid image geometry or box coordinates.")
    if (np.any(boxes[:, :2] < 0) or np.any(boxes[:, 2:] > [w, h])
            or np.any(boxes[:, 2:] <= boxes[:, :2])):
        raise ValueError("Source box is outside the image or degenerate.")
    boxes *= [W/w, H/h, W/w, H/h]
    if horizontal_flip:
        boxes[:, [0, 2]] = W - boxes[:, [2, 0]]
    return boxes


def box_centres(boxes):
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    return (boxes[:, :2] + boxes[:, 2:]) / 2


# ===================== 02. Anchor and Detection Diagnostics ===================
def assign_anchors(anchors, references, positive=0.7, negative=0.3):
    """Teaching matcher: 1 positive, 0 negative, -1 ignored; no forced match."""
    anchors = np.asarray(anchors, float).reshape(-1, 4)
    references = np.asarray(references, float).reshape(-1, 4)
    if not 0 <= negative < positive <= 1:
        raise ValueError("Require 0 <= negative < positive <= 1.")
    if not len(references):
        return np.zeros(len(anchors), dtype=int), np.full(len(anchors), -1)
    overlaps = np.stack([box_iou(r, anchors) for r in references], axis=1)
    best = overlaps.argmax(axis=1)
    score = overlaps[np.arange(len(anchors)), best]
    labels = np.where(score >= positive, 1, np.where(score < negative, 0, -1))
    return labels, np.where(labels == 1, best, -1)


def detection_details(rows, predictions, threshold, iou_threshold=0.5):
    """Ranked one-to-one matching; reference-relative, not clinical errors."""
    from detection_evaluation import reconcile

    lookup = {p["image_id"]: p for p in reconcile(rows, predictions)}
    references, detections = [], []
    for row in rows:
        image_id = row["image_id"]
        gt = np.asarray(row["boxes"], float).reshape(-1, 4)
        pred = lookup[image_id]
        matched = {}
        for k, (box, score) in enumerate(zip(pred["boxes"], pred["scores"])):
            if score < threshold:
                continue
            box = np.asarray(box, float)
            overlaps = box_iou(box, gt)
            eligible = [int(j) for j in np.argsort(-overlaps, kind="stable")
                        if j not in matched and overlaps[j] >= iou_threshold]
            best = float(overlaps.max()) if len(overlaps) else 0.0
            j = eligible[0] if eligible else -1
            if j >= 0:
                error = float(np.linalg.norm(box_centres([box])[0]
                                             - box_centres([gt[j]])[0]))
                matched[j] = (k, float(overlaps[j]), error, float(score))
                kind = "matched"
            else:
                kind = ("duplicate" if best >= iou_threshold else
                        "localisation" if best > 0 else "unmatched")
            detections.append({"image_id": image_id, "prediction_index": k,
                               "reference_index": j, "score": score,
                               "best_iou": best, "error_type": kind})
        for j, box in enumerate(gt):
            item = matched.get(j)
            area = float(np.prod(box[2:] - box[:2]))
            references.append({"image_id": image_id, "reference_index": j,
                               "area_px2": area, "detected": item is not None,
                               "matched_iou": item[1] if item else np.nan,
                               "centre_error_px": item[2] if item else np.nan,
                               "matched_score": item[3] if item else np.nan})
    return references, detections

