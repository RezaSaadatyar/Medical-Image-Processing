# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Image sources, explicit feature contracts and controlled fitting."""
from pathlib import Path
import hashlib
import json
import random
from uuid import uuid4
from warnings import warn
import numpy as np
import pandas as pd
import torch
from torch import nn
from models.cnn import conv_feature_layers
from PIL import Image
from probe_protocol import metrics, probe, subset
from core.checkpoint import checkpoint_digest

SEED = 42
MODELS = {"dino": "facebook/dinov2-small", "mae": "facebook/vit-mae-base"}


def seed(value=SEED):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(value)


def source(name, split, cache, size=28):
    """Return decoded uint8 images, labels, split-local IDs and provenance."""
    if split not in {"train", "val", "test"}:
        raise ValueError("Use the declared split roles.")
    if name == "synthetic":
        if size != 28:
            raise ValueError("Synthetic ellipses use a fixed 28 × 28 raster.")
        rng = np.random.default_rng({"train": 41, "val": 42, "test": 43}[split])
        y = np.repeat(np.arange(3), 64 if split == "train" else 24)
        yy, xx = np.mgrid[:28, :28]
        images = []
        for c in y:
            cx, cy = 14+rng.uniform(-3,3), 14+rng.uniform(-3,3)
            shape = ((xx-cx)/(3+c*2))**2 + ((yy-cy)/(7-c))**2 <= 1
            images.append(np.clip(25+170*shape+rng.normal(0,12,(28,28)),0,255))
        imgs = np.asarray(images, dtype=np.uint8)
        meta = {"source": name, "release": "phantom-v1", "size": 28,
                "label_map": {"0":"ellipse A","1":"ellipse B","2":"ellipse C"},
                "grouping":"independent simulated objects", "licence":"original simulation"}
    else:
        from importlib.metadata import version
        import medmnist
        from medmnist import INFO
        if name not in INFO:
            raise ValueError(f"Unknown MedMNIST image dataset: {name}.")
        info = INFO[name]
        if info["task"] not in {"multi-class", "binary-class", "ordinal-regression"}:
            raise ValueError("This protocol requires a single categorical target.")
        Path(cache).mkdir(parents=True, exist_ok=True)
        ds = getattr(medmnist, info["python_class"])(
            split=split, size=size, download=True, root=str(cache))
        imgs, y = ds.imgs, ds.labels.ravel()
        if (imgs.dtype != np.uint8 or imgs.ndim not in (3, 4)
                or imgs.shape[1:3] != (size, size)
                or (imgs.ndim == 4 and imgs.shape[-1] != 3)
                or y.dtype.kind not in "iu" or len(imgs) != len(y)
                or not set(map(str, np.unique(y))) <= set(info["label"])):
            raise ValueError("Expected aligned 2D categorical RGB or greyscale images.")
        meta = {"source": name, "release": "MedMNIST package "+version("medmnist"),
                "size": size, "label_map": info["label"], "licence": info["license"],
                "grouping":"official partitions; patient/donor linkage not used or certified"}
    ids = np.array([f"{name}:{size}:{split}:{i}" for i in range(len(y))])
    return imgs, np.asarray(y,dtype=np.int64), ids, meta


def digest(im):
    return hashlib.sha256(np.ascontiguousarray(im).tobytes()).hexdigest()


def make_manifest(name, cache, size=28, cap=64):
    """Exclude exact duplicates across splits; never infer patient identity."""
    seen = set()
    rows = []
    for split in ("train","val","test"):
        imgs, y, ids, meta = source(name, split, cache, size)
        eligible = subset(y, cap, SEED) if split == "train" else np.arange(len(y))
        for i in eligible:
            h = digest(imgs[i])
            keep = h not in seen
            rows.append({"split":split,"row":int(i),"id":ids[i],"label":int(y[i]),
                         "sha256":h,"eligible":keep})
            seen.add(h)
    return pd.DataFrame(rows), meta


def load_split(manifest, meta, split, cache):
    imgs, y, ids, actual = source(meta["source"], split, cache, meta["size"])
    if json.loads(json.dumps(actual)) != meta:
        raise ValueError("Source metadata differs from the saved protocol.")
    required = {"split", "eligible", "row", "id", "label", "sha256"}
    if not required <= set(manifest) or manifest["eligible"].dtype.kind != "b":
        raise ValueError("The manifest must contain a boolean eligibility field and source identity.")
    sel = manifest.loc[manifest.split.eq(split) & manifest.eligible]
    if sel.empty or sel.id.duplicated().any() or sel.row.dtype.kind not in "iu":
        raise ValueError("Missing or duplicated eligible IDs, or invalid row indices.")
    i = sel.row.to_numpy(dtype=int)
    if np.any((i < 0) | (i >= len(imgs))):
        raise ValueError("Manifest row lies outside its source partition.")
    if not np.array_equal(ids[i], sel.id.to_numpy()) or not np.array_equal(y[i],sel.label):
        raise ValueError("Source identity or label alignment changed.")
    if any(digest(im) != h for im,h in zip(imgs[i],sel.sha256)):
        raise ValueError("Decoded source differs from the protocol.")
    return imgs[i], y[i], ids[i]


def tensor(images, device):
    a = torch.as_tensor(np.array(images,copy=True),device=device).float()/255
    if a.ndim == 3:
        a = a.unsqueeze(1).repeat(1,3,1,1)
    else:
        a = a.permute(0,3,1,2)
    return torch.nn.functional.interpolate(a,size=(28,28),mode="bilinear",
                                          align_corners=False,antialias=True)


class TinyCNN(nn.Module):
    """Configurable small RGB teaching encoder; default state layout retained."""
    def __init__(self, widths=(16,32), dim=48, normalization="none", dropout=0., kernel=3):
        super().__init__()
        if dim < 1 or kernel % 2 != 1 or normalization not in ("none", "batch", "group"):
            raise ValueError("Invalid encoder architecture.")
        self.dim = dim
        layers = conv_feature_layers(
            3, widths, kernel_size=kernel, normalization=normalization,
            activation="gelu", dropout=dropout, pool_after=(0,) if len(widths) > 1 else (),
        )
        self.body = nn.Sequential(*layers, nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(),
                                  nn.Linear(4 * widths[-1], dim))

    def forward(self,x):
        return self.body(x)


def extract(model, images, device, batch=32):
    model.eval()
    with torch.inference_mode():
        return np.concatenate([model(tensor(images[i:i+batch],device)).cpu().numpy()
                               for i in range(0,len(images),batch)])


def augment(x, strength=0.08):
    # Small translations and intensity jitter; no assumption of flip invariance.
    shift = torch.randint(-1,2,(2,)).tolist()
    return (torch.roll(x,shift,(-2,-1)) +
            strength*torch.randn_like(x)).clamp(0,1)


def train_loop(*args, **kwargs):
    """Compatibility import for the canonical shared training implementation."""
    from foundation_training import train_loop as fit
    return fit(*args, **kwargs)


def save_bank(path, features, labels, ids, provenance):
    if (np.ndim(labels) != 1 or np.ndim(ids) != 1 or not len(ids)
            or len(features) != len(labels) or len(labels) != len(ids)
            or len(set(ids)) != len(ids)):
        raise ValueError("Feature/label/ID alignment failed.")
    if features.ndim != 2 or not np.isfinite(features).all():
        raise ValueError("Expected a finite N by D feature matrix.")
    meta = dict(provenance,dimension=int(features.shape[1]),dtype=str(features.dtype))
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, X=features, y=labels, ids=np.asarray(ids, dtype=str),
                                provenance=json.dumps(meta, sort_keys=True))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def read_bank(path, expected_ids, expected_labels):
    with np.load(path,allow_pickle=False) as f:
        X,y,ids = f["X"],f["y"],f["ids"]
        meta = json.loads(f["provenance"].item())
    if (X.ndim != 2 or y.ndim != 1 or ids.ndim != 1 or not len(ids)
            or len(set(ids)) != len(ids)
            or not np.isfinite(X).all() or X.shape[1] != meta["dimension"]
            or str(X.dtype)!=meta["dtype"] or not np.array_equal(ids,expected_ids)
            or not np.array_equal(y,expected_labels) or len(X)!=len(ids)):
        raise ValueError(f"Incompatible feature bank: {path}")
    return X,meta


def verify_bank_checkpoint(path, provenance):
    """Check local weights against the fit that produced the feature bank."""
    expected = provenance.get("checkpoint_sha256")
    if expected is None:
        warn(f"{Path(path).name}: legacy feature bank has no checkpoint digest.", stacklevel=2)
        return
    with Path(path).open("rb") as stream:
        if checkpoint_digest(stream) != expected:
            raise ValueError(f"Checkpoint and feature bank come from different fits: {path}.")


def stage_features(model, name, stage, splits, meta, device, output, extra=None, *, checkpoint=None):
    provenance = {"source":meta,"encoder":name,"pooling":"global",
                  "processor":"RGB, bilinear 28, [0,1]","revision":"local checkpoint",
                  "pretraining_overlap":"not applicable to local training; split audit only"}
    provenance.update(extra or {})
    if checkpoint is not None:
        with Path(checkpoint).open("rb") as stream:
            provenance["checkpoint_sha256"] = checkpoint_digest(stream)
    for split,(images,y,ids) in splits.items():
        save_bank(output/f"{stage:02d}_{name}_{split}.npz",
                  extract(model,images,device),y,ids,provenance)
    X,_ = read_bank(output/f"{stage:02d}_{name}_train.npz",splits["train"][2],splits["train"][1])
    V,_ = read_bank(output/f"{stage:02d}_{name}_val.npz",splits["val"][2],splits["val"][1])
    pred = probe(X,splits["train"][1]).predict(V)
    return dict(encoder=name,**metrics(splits["val"][1],pred))


def backbone(kind, revision=None, device="cpu"):
    from huggingface_hub import HfApi
    from transformers import AutoImageProcessor, AutoModel, ViTMAEModel
    name = MODELS[kind]
    revision = revision or HfApi().model_info(name).sha
    processor = AutoImageProcessor.from_pretrained(name,revision=revision)
    cls = ViTMAEModel if kind=="mae" else AutoModel
    model = cls.from_pretrained(name,revision=revision,use_safetensors=True)
    if kind=="mae":
        model.config.mask_ratio=0.
    return model.to(device).eval(),processor,revision


def pixels(processor, images, device):
    return processor(images=[Image.fromarray(a).convert("RGB") for a in images],
                     return_tensors="pt").pixel_values.to(device)


def encode(model, processor, images, kind, device, pooling="cls"):
    x = pixels(processor,images,device)
    kwargs = {}
    if kind=="mae":
        p=model.config.patch_size
        n=(x.shape[-2]//p)*(x.shape[-1]//p)
        kwargs["noise"]=torch.arange(n,device=device).float().expand(len(x),-1)
    z=model(pixel_values=x,**kwargs).last_hidden_state
    return z[:,0] if pooling=="cls" else z[:,1:].mean(1)


def pretrained_bank(kind,stage,splits,meta,device,output,revision=None):
    model,proc,revision=backbone(kind,revision,device)
    provenance={"source":meta,"encoder":MODELS[kind],"revision":revision,
                "processor":proc.to_dict(),"pooling":"cls","pretraining_overlap":"unknown"}
    for split,(images,y,ids) in splits.items():
        with torch.inference_mode():
            X=np.concatenate([encode(model,proc,images[i:i+16],kind,device).cpu().numpy()
                              for i in range(0,len(images),16)])
        save_bank(output/f"{stage:02d}_{kind}_{split}.npz",X,y,ids,provenance)
    return provenance

