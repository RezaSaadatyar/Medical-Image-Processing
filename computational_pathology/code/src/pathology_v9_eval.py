# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Shared patch descriptors, batch construction and optional licensed encoders."""

import json
from pathlib import Path
from uuid import uuid4
from warnings import warn

import numpy as np
import pandas as pd
import torch
from skimage.feature import hog
from PIL import Image

STAGE04_INPUTS = (
    "04_synthetic_bags.npz", "04_synthetic_models.pt", "04_synthetic_patch_logistic.joblib",
    "04_synthetic_selection.csv", "04_synthetic_validation_predictions.csv", "04_architectures.json",
)
STAGE04_PROVENANCE = "04_synthetic_provenance.json"
SYNTHETIC_ROSTER = {
    "patch": ("handcrafted", "cnn", "vit"),
    "bag": ("mean", "max", "attention", "position_attention"),
}


# ============== 01. Shared Synthetic Patch and Batch Interfaces ==============

def reconcile_synthetic_validation(validation, data):
    """Verify every method against its full Validation unit, donor and label reference."""
    from pathology_metrics import reconcile

    mask, labels = data["valid"], data["instance_labels"]
    is_validation = data["split"] == "val"
    donors = data["donor_id"]
    rows, columns = np.where(mask & is_validation[:, None])
    references = {
        "patch": pd.DataFrame({
            "unit_id": [f"{donors[i]}-patch-{j}" for i, j in zip(rows, columns, strict=True)],
            "patient": donors[rows], "label": labels[rows, columns],
        }),
        "bag": pd.DataFrame({
            "unit_id": donors[is_validation], "patient": donors[is_validation],
            "label": data["target"][is_validation],
        }),
    }
    if set(validation.task) != set(references):
        raise ValueError("Unexpected synthetic Validation tasks.")
    for task, reference in references.items():
        prediction = validation.loc[validation.task.eq(task)].rename(columns={"donor_id": "patient"})
        reconcile(prediction, reference, SYNTHETIC_ROSTER[task], "unit_id")


def _stage04_digests(output_dir):
    from core.checkpoint import checkpoint_digest
    from core.checkpoint_paths import stage_file

    digests = {}
    for name in STAGE04_INPUTS:
        with stage_file(output_dir, name).open("rb") as stream:
            digests[name] = checkpoint_digest(stream)
    return digests


def write_stage04_provenance(output_dir):
    """Bind the complete synthetic Stage 04 handoff after writing its components."""
    path = Path(output_dir) / STAGE04_PROVENANCE
    contents = {"schema": "mip10.stage04.v1", "sha256": _stage04_digests(output_dir)}
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(contents, indent=2), encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def verify_stage04_provenance(output_dir):
    """Reject mixed Stage 04 files before consuming any model or threshold."""
    path = Path(output_dir) / STAGE04_PROVENANCE
    if not path.is_file():
        warn("Legacy Stage 04 artifacts have no fit provenance. Regenerate Stage 04 to verify the handoff.",
             stacklevel=2)
        return
    expected = json.loads(path.read_text(encoding="utf-8"))
    if expected.get("schema") != "mip10.stage04.v1" or expected.get("sha256") != _stage04_digests(output_dir):
        raise ValueError("Stage 04 provenance mismatch. Restore all artifacts from the same run.")


def plot_test_bag(tiles, reference, score, threshold, *, title, columns=4):
    """Show every valid input tile for one held-out bag and its bag prediction."""
    import matplotlib.pyplot as plt

    cols = min(columns, len(tiles))
    rows = (len(tiles) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows + 1),
                             squeeze=False, layout="constrained")
    for ax in axes.flat:
        ax.axis("off")
    for ax, tile in zip(axes.flat, tiles):
        ax.imshow(np.moveaxis(tile, 0, -1))
    prediction = int(score >= threshold)
    fig.suptitle(f"{title} | reference {int(reference)} | prediction {prediction} | P(positive) {score:.1%}")
    return fig


def patch_features(arr):
    rows=[]
    for image in arr:
        grey=image.mean(0)
        rows.append(np.r_[image.mean((1,2)),image.std((1,2)),
                          hog(grey,orientations=9,pixels_per_cell=(8,8),
                              cells_per_block=(2,2),feature_vector=True)])
    return np.stack(rows)


def batches(inputs,y,batch=16,shuffle=False):
    order=np.random.default_rng(17).permutation(len(y)) if shuffle else np.arange(len(y))
    return [([torch.from_numpy(x[idx]) for x in inputs],torch.from_numpy(y[idx]))
            for idx in (order[start:start+batch] for start in range(0,len(order),batch))]


def ece(labels,scores,bins=10):
    """Equal-width bins, including score 1 in the final bin."""
    y,p=np.asarray(labels,float),np.asarray(scores,float)
    if y.shape!=p.shape or not len(y) or not np.isfinite(p).all() or (p<0).any() or (p>1).any():
        raise ValueError("Invalid probability evidence.")
    index=np.minimum((p*bins).astype(int),bins-1)
    return float(sum(np.mean(index==k)*abs(y[index==k].mean()-p[index==k].mean())
                     for k in range(bins) if np.any(index==k)))


# ================ 02. Optional Authorised Specialist Encoders ================

def load_foundation(name,device):
    """Load only explicitly requested publisher weights; caller must verify terms."""
    if name=="uni":
        import timm
        from timm.data import resolve_data_config, create_transform

        model=timm.create_model("hf-hub:MahmoodLab/UNI",pretrained=True,
                                init_values=1e-5,dynamic_img_size=True)
        transform=create_transform(**resolve_data_config(model.pretrained_cfg,model=model),
                                   is_training=False)
        encode=lambda m,x:m(x)
    elif name=="conch":
        from huggingface_hub import get_token
        from conch.open_clip_custom import create_model_from_pretrained

        token=get_token()
        if not token:
            raise RuntimeError("Authenticate privately after obtaining CONCH access.")
        model,transform=create_model_from_pretrained(
            "conch_ViT-B-16","hf_hub:MahmoodLab/conch",hf_auth_token=token)
        encode=lambda m,x:m.encode_image(x,proj_contrast=False,normalize=False)
    else:
        raise ValueError("Choose uni or conch; no silent proxy substitution.")
    model=model.to(device).eval()
    model.requires_grad_(False)
    return model,transform,encode


@torch.inference_mode()
def extract_foundation(model,transform,encode,cache,table,device,batch=16):
    from pathology_data import read_patch

    if table.patch_id.duplicated().any():
        raise ValueError("Duplicate patch identifiers.")
    parts=[]
    for start in range(0,len(table),batch):
        ids=table.patch_id.iloc[start:start+batch]
        x=torch.stack([transform(Image.fromarray(read_patch(cache,k))) for k in ids]).to(device)
        z=encode(model,x)
        if z.ndim!=2 or len(z)!=len(ids) or not torch.isfinite(z).all():
            raise ValueError("Unexpected specialist embedding interface.")
        parts.append(z.float().cpu().numpy())
    return np.concatenate(parts)
