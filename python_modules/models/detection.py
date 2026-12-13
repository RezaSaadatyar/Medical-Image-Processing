# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Portable object detectors; independent of study datasets and paths."""

import torch
from torchvision.models import ResNet50_Weights, VGG16_Weights
from torchvision.models.detection import (
    fasterrcnn_mobilenet_v3_large_320_fpn,
    FasterRCNN_MobileNet_V3_Large_320_FPN_Weights,
    retinanet_resnet50_fpn, ssd300_vgg16,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops.misc import FrozenBatchNorm2d

def _freeze_backbone_norms(module):
    """Match the pretrained Torchvision backbone's FrozenBatchNorm structure."""
    for name, child in list(module.named_children()):
        if isinstance(child, torch.nn.BatchNorm2d):
            setattr(module, name, FrozenBatchNorm2d(child.num_features, eps=child.eps))
        else:
            _freeze_backbone_norms(child)


def build_detector(name, *, num_foreground_classes=1, image_size=384,
                   score_floor=.001, nms_iou=.5, max_detections=100,
                   pretrained=True, restoring=False, model_kwargs=None):
    """Construct a portable Torchvision detector with native training outputs.

    name selects faster_rcnn (MobileNetV3-FPN), ssd300 (VGG16) or
    retinanet (ResNet50-FPN). num_foreground_classes excludes background.
    Faster R-CNN/SSD targets use labels 1..K; RetinaNet uses 0..K-1.
    Inputs are lists of RGB (C,H,W) float tensors in [0,1], with C=3,
    H height and W width. Targets are lists of dictionaries containing
    absolute xyxy boxes and int64 labels. Native transforms resize images;
    SSD retains its native 300-pixel internal grid.
    Training returns a dictionary of native loss components, evaluation a
    list of boxes, labels and confidence scores on the input grid.
    model_kwargs supplies supported native constructor options. restoring
    reproduces the frozen BatchNorm layout for pretrained weights without
    downloading them. No dataset, checkpoint path or study is required.
    """
    kwargs=dict(model_kwargs or {})
    if name == "faster_rcnn":
        weights = (FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.COCO_V1
                   if pretrained else None)
        model = fasterrcnn_mobilenet_v3_large_320_fpn(
            weights=weights, weights_backbone=None, min_size=image_size, max_size=image_size,
            box_score_thresh=score_floor, box_nms_thresh=nms_iou,
            box_detections_per_img=max_detections, **kwargs)
        width = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(width, num_foreground_classes + 1)
    elif name == "ssd300":
        backbone = VGG16_Weights.IMAGENET1K_FEATURES if pretrained else None
        # SSD includes background and uses a native 300 grid.
        model = ssd300_vgg16(
            weights=None, weights_backbone=backbone, num_classes=num_foreground_classes + 1,
            score_thresh=score_floor, nms_thresh=nms_iou,
            detections_per_img=max_detections, **kwargs)
    elif name == "retinanet":
        # RetinaNet uses sigmoid foreground logits, so one foreground
        # class has index 0; background anchors have no positive target.
        backbone = ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        model = retinanet_resnet50_fpn(
            weights=None, weights_backbone=backbone, num_classes=num_foreground_classes,
            min_size=image_size, max_size=image_size, score_thresh=score_floor,
            nms_thresh=nms_iou, detections_per_img=max_detections, **kwargs)
    else:
        raise ValueError(name)
    if restoring and name != "ssd300":
        _freeze_backbone_norms(model.backbone)
    return model

