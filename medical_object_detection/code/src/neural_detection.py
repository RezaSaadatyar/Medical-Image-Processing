# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Faster R-CNN, RetinaNet and DETR with common Validation checkpoint selection."""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch.nn.utils import clip_grad_norm_
from torchvision.models import ResNet50_Weights, VGG16_Weights
from torchvision.models.detection import (
    fasterrcnn_mobilenet_v3_large_320_fpn,
    FasterRCNN_MobileNet_V3_Large_320_FPN_Weights,
    retinanet_resnet50_fpn, ssd300_vgg16,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops.misc import FrozenBatchNorm2d

from detection_config import (SIZE, EPOCHS, BATCHES, LR, SCORE_FLOOR,
                              MAX_DETECTIONS, NMS_IOU, DETR_ID, protocol,
                              seed_everything)
from detection_data import make_loader
from detection_evaluation import prediction, coco_metrics

# =================== 01. Torchvision Detector Definitions ====================
def _freeze_backbone_norms(module):
    """Match the pretrained Torchvision backbone's FrozenBatchNorm structure."""
    for name, child in list(module.named_children()):
        if isinstance(child, torch.nn.BatchNorm2d):
            setattr(module, name, FrozenBatchNorm2d(child.num_features, eps=child.eps))
        else:
            _freeze_backbone_norms(child)


def build_torchvision(name, pretrained=True):
    if name == "faster_rcnn":
        weights = (FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.COCO_V1
                   if pretrained else None)
        model = fasterrcnn_mobilenet_v3_large_320_fpn(
            weights=weights, weights_backbone=None, min_size=SIZE, max_size=SIZE,
            box_score_thresh=SCORE_FLOOR, box_nms_thresh=NMS_IOU,
            box_detections_per_img=MAX_DETECTIONS)
        width = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(width, 2)
    elif name == "ssd300":
        backbone = VGG16_Weights.IMAGENET1K_FEATURES if pretrained else None
        # SSD includes background and uses a native 300 grid.
        model = ssd300_vgg16(
            weights=None, weights_backbone=backbone, num_classes=2,
            score_thresh=SCORE_FLOOR, nms_thresh=NMS_IOU,
            detections_per_img=MAX_DETECTIONS)
    elif name == "retinanet":
        # RetinaNet uses sigmoid foreground logits, so one foreground
        # class has index 0; background anchors have no positive target.
        backbone = ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        model = retinanet_resnet50_fpn(
            weights=None, weights_backbone=backbone, num_classes=1,
            min_size=SIZE, max_size=SIZE, score_thresh=SCORE_FLOOR,
            nms_thresh=NMS_IOU, detections_per_img=MAX_DETECTIONS)
    else:
        raise ValueError(name)
    if not pretrained and name != "ssd300":
        _freeze_backbone_norms(model.backbone)
    return model

def torchvision_loss(name, model, images, targets, device):
    images = [x.to(device) for x in images]
    objects = [{"boxes": t["boxes"].to(device),
                "labels": (t["labels"] if name in {"faster_rcnn", "ssd300"}
                           else torch.zeros_like(t["labels"])).to(device)}
               for t in targets]
    losses = model(images, objects)
    return sum(losses.values())

@torch.inference_mode()
def predict_torchvision(name, model, loader, device):
    model.to(device).eval()
    records = []
    foreground = 1 if name in {"faster_rcnn", "ssd300"} else 0
    for images, targets in loader:
        outputs = model([x.to(device) for x in images])
        for t, out in zip(targets, outputs):
            keep = out["labels"] == foreground
            records.append(prediction(t["image_id"].item(),
                                      out["boxes"][keep].cpu().numpy(),
                                      out["scores"][keep].cpu().numpy()))
    return records

# ================= 02. DETR Model and COCO Label Conversion ==================
def build_detr(cache):
    from huggingface_hub import model_info
    from transformers import DetrForObjectDetection, DetrImageProcessor

    revision = model_info(DETR_ID).sha
    if not revision:
        raise RuntimeError("Cannot identify the pretrained DETR revision.")
    hf_cache = cache / "weights" / "huggingface"
    processor = DetrImageProcessor.from_pretrained(
        DETR_ID, revision=revision, cache_dir=hf_cache, do_resize=False)
    model = DetrForObjectDetection.from_pretrained(
        DETR_ID, revision=revision, cache_dir=hf_cache, num_labels=1,
        id2label={0: "polyp"}, label2id={"polyp": 0},
        ignore_mismatched_sizes=True, use_safetensors=True)
    # Save the exact configuration and preprocessing for offline restoration.
    config_dir = cache / "checkpoints" / "detr_configuration"
    config_dir.mkdir(parents=True, exist_ok=True)
    model.config.use_pretrained_backbone = False
    model.config.save_pretrained(config_dir)
    processor.save_pretrained(config_dir)
    (config_dir / "source_revision.txt").write_text(revision+"\n")
    return model, processor, revision

def detr_batch(processor, images, targets=None):
    kwargs = {"images": list(images), "do_rescale": False,
              "do_resize": False, "return_tensors": "pt"}
    if targets is not None:
        annotations = []
        for target in targets:
            boxes = []
            for x1, y1, x2, y2 in target["boxes"].tolist():
                w, h = x2-x1, y2-y1
                boxes.append({"bbox": [x1,y1,w,h], "category_id": 0,
                              "area": w*h, "iscrowd": 0})
            annotations.append({"image_id": target["image_id"].item(),
                                "annotations": boxes})
        kwargs["annotations"] = annotations
    return processor(**kwargs)

def detr_loss(processor, model, images, targets, device):
    batch = detr_batch(processor, images, targets)
    labels = [{k: v.to(device) for k, v in t.items()} for t in batch.pop("labels")]
    inputs = {k: v.to(device) for k, v in batch.items()}
    return model(**inputs, labels=labels).loss

@torch.inference_mode()
def predict_detr(model, processor, loader, device):
    model.to(device).eval()
    records = []
    for images, targets in loader:
        batch = detr_batch(processor, images)
        outputs = model(**{k: v.to(device) for k, v in batch.items()})
        sizes = torch.tensor([[SIZE, SIZE]]*len(images), device=device)
        result = processor.post_process_object_detection(
            outputs, threshold=SCORE_FLOOR, target_sizes=sizes)
        for t, out in zip(targets, result):
            records.append(prediction(t["image_id"].item(),
                                      out["boxes"].cpu().numpy(),
                                      out["scores"].cpu().numpy()))
    return records

# ================ 03. Training and Validation-Selected State =================
def fit_detector(name, cache, train_rows, val_rows, device):
    seed_everything()
    processor, revision = None, None
    if name == "detr":
        model, processor, revision = build_detr(cache)
    else:
        model = build_torchvision(name)
    model.to(device)
    train_loader = make_loader(cache, train_rows, BATCHES[name], shuffle=True)
    val_loader = make_loader(cache, val_rows, BATCHES[name])
    optimiser = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=LR[name], weight_decay=1e-4)
    best = -1.0
    history = []
    best_predictions = None
    checkpoint = cache / "checkpoints" / f"{name}.pt"
    for epoch in range(1, EPOCHS[name]+1):
        model.train()
        started = perf_counter()
        loss_sum, seen = 0.0, 0
        for images, targets in train_loader:
            optimiser.zero_grad(set_to_none=True)
            loss = (detr_loss(processor, model, images, targets, device)
                    if name == "detr" else
                    torchvision_loss(name, model, images, targets, device))
            if not torch.isfinite(loss):
                raise ValueError(f"{name}: non-finite loss.")
            loss.backward()
            clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimiser.step()
            loss_sum += loss.item()*len(images)
            seen += len(images)
        elapsed = perf_counter()-started
        predictions = (predict_detr(model, processor, val_loader, device)
                       if name == "detr" else
                       predict_torchvision(name, model, val_loader, device))
        values = coco_metrics(val_rows, predictions)
        history.append({"model": name, "epoch": epoch,
                        "training_loss": loss_sum/seen,
                        "training_seconds": elapsed, **values})
        print(name, "epoch", epoch, "Validation AP:", round(values["ap_50_95"],4))
        if values["ap_50_95"] > best:
            best = values["ap_50_95"]
            best_predictions = predictions
            saved = {"model": name, "protocol": protocol(), "epoch": epoch,
                     "revision": revision, "state_dict": model.state_dict()}
            temporary = checkpoint.with_suffix(".tmp")
            torch.save(saved, temporary)
            temporary.replace(checkpoint)
    if best_predictions is None:
        raise RuntimeError("No checkpoint selected.")
    del model, optimiser
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return pd.DataFrame(history), best_predictions

# ==================== 04. Restore Frozen Neural Detectors ====================
def restore_detector(name, cache, device):
    path = cache / "checkpoints" / f"{name}.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Run the producing notebook: {path}")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["model"] != name or saved["protocol"] != protocol():
        raise ValueError("Checkpoint protocol does not match the current study.")
    processor = None
    if name == "detr":
        from transformers import DetrConfig, DetrForObjectDetection, DetrImageProcessor
        config_dir = cache / "checkpoints" / "detr_configuration"
        revision = (config_dir / "source_revision.txt").read_text().strip()
        if revision != saved["revision"]:
            raise ValueError("DETR configuration does not match the checkpoint revision.")
        config = DetrConfig.from_pretrained(config_dir, local_files_only=True)
        config.use_pretrained_backbone = False
        model = DetrForObjectDetection(config)
        processor = DetrImageProcessor.from_pretrained(config_dir, local_files_only=True)
    else:
        model = build_torchvision(name, pretrained=False)
    model.load_state_dict(saved["state_dict"])
    return model.to(device).eval(), processor

def score_detector(name, cache, rows, device, corruption=None):
    model, processor = restore_detector(name, cache, device)
    loader = make_loader(cache, rows, BATCHES[name], corruption=corruption)
    result = (predict_detr(model, processor, loader, device) if name == "detr"
              else predict_torchvision(name, model, loader, device))
    del model, loader
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


# ======================= 05. Inspect the Fitted RPN ==========================
@torch.inference_mode()
def inspect_rpn(cache, rows, device, budgets=(10, 50, 100, 300),
                thresholds=(0.5, 0.75)):
    """Return per-reference proposal recall and native anchor assignment."""
    from collections import OrderedDict
    from torchvision.ops import box_iou

    model, _ = restore_detector("faster_rcnn", cache, device)
    loader = make_loader(cache, rows, BATCHES["faster_rcnn"])
    recall, assignment = [], []
    for images, targets in loader:
        ids = [int(t["image_id"].item()) for t in targets]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        image_list, targets = model.transform(
            [im.to(device) for im in images], targets)
        features = model.backbone(image_list.tensors)
        if isinstance(features, torch.Tensor):
            features = OrderedDict([("0", features)])
        proposals, _ = model.rpn(image_list, features)
        anchors = model.rpn.anchor_generator(image_list, list(features.values()))
        labels, _ = model.rpn.assign_targets_to_anchors(anchors, targets)
        for image_id, prop, target, label in zip(ids, proposals, targets, labels):
            refs = target["boxes"]
            assignment.append({"image_id": image_id,
                               "positive": int((label == 1).sum().item()),
                               "negative": int((label == 0).sum().item()),
                               "ignored": int((label < 0).sum().item()),
                               "retained_proposals": len(prop)})
            for k in budgets:
                ious = box_iou(refs, prop[:k])
                best = (ious.max(dim=1).values if len(prop)
                        else refs.new_zeros(len(refs)))
                for j, overlap in enumerate(best.tolist()):
                    for threshold in thresholds:
                        recall.append({"image_id": image_id, "reference_index": j,
                                       "budget": k, "iou_threshold": threshold,
                                       "best_iou": overlap,
                                       "recalled": overlap >= threshold})
    return pd.DataFrame(recall), pd.DataFrame(assignment)
