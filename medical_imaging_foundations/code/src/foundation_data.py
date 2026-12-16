# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Read public teaching examples and cache MedMNIST in the runtime."""

from pathlib import Path
import os
import sys

import numpy as np

# ============================= 01. Runtime Cache =============================
def runtime_cache():
    """Respect MEDICAL_IMAGE_CACHE and use a writable per-user path locally."""
    default = Path("/content") if "google.colab" in sys.modules else Path.home() / ".cache"
    base = Path(os.environ.get("MEDICAL_IMAGE_CACHE", default / "medical_image_cache"))
    base.mkdir(parents=True, exist_ok=True)
    return base

# ======================= 02. DICOM and NIfTI Examples ========================
def dicom_example(modality):
    """Return the decoded teaching image and non-identifying geometry fields."""
    import pydicom
    from pydicom.data import get_testdata_file
    from pydicom.pixels import apply_modality_lut

    names = {"CT": "CT_small.dcm", "MR": "MR_small.dcm"}
    if modality not in names:
        raise ValueError("Select CT or MR.")
    path = get_testdata_file(names[modality])
    if path is None:
        raise FileNotFoundError(f"pydicom example missing: {names[modality]}")
    ds = pydicom.dcmread(path)
    stored = np.asarray(ds.pixel_array)
    if stored.ndim != 2:
        raise ValueError("Expected a single two-dimensional example.")
    values = np.asarray(apply_modality_lut(stored, ds), dtype=np.float64)
    spacing = tuple(float(x) for x in ds.PixelSpacing) if (
        "PixelSpacing" in ds) else None
    if spacing is not None and (len(spacing) != 2 or min(spacing) <= 0):
        raise ValueError("Invalid in-plane spacing.")
    units = "HU" if modality == "CT" and str(
        getattr(ds, "RescaleType", "")).upper() == "HU" else (
        "modality values" if modality == "CT" else "MR signal units")
    info = {
        "source": names[modality], "modality": str(ds.Modality),
        "rows": int(ds.Rows), "columns": int(ds.Columns),
        "bits_stored": int(ds.BitsStored),
        "photometric": str(ds.PhotometricInterpretation),
        "spacing_row_mm": spacing[0] if spacing else np.nan,
        "spacing_column_mm": spacing[1] if spacing else np.nan,
        "rescale_slope": float(getattr(ds, "RescaleSlope", 1)),
        "rescale_intercept": float(getattr(ds, "RescaleIntercept", 0)),
        "units": units,
    }
    return stored, values, info

def nifti_example():
    """Load the small official NiBabel documentation example."""
    import nibabel as nib
    from nibabel.testing import data_path

    path = Path(data_path) / "example4d.nii.gz"
    if not path.is_file():
        raise FileNotFoundError(f"NiBabel teaching example missing: {path}")
    return nib.load(path)

# ====================== 03. MedMNIST Teaching Examples =======================
def medmnist_example(flag, index=0):
    """Read one Train image; only public example-level metadata are returned."""
    import medmnist

    allowed = {"pathmnist", "breastmnist", "pneumoniamnist"}
    if flag not in allowed:
        raise ValueError(f"Unsupported teaching dataset: {flag}")
    root = runtime_cache() / flag
    root.mkdir(parents=True, exist_ok=True)
    # Reuse an existing 64-pixel PathMNIST archive if available. Otherwise
    # use the lightweight 28-pixel archive for this teaching example.
    size = (64 if flag != "pathmnist" or
            (root / "pathmnist_64.npz").is_file() else 28)
    info = medmnist.INFO[flag]
    cls = getattr(medmnist, info["python_class"])
    dataset = cls(split="train", root=str(root), size=size, download=True)
    if not 0 <= index < len(dataset):
        raise IndexError("Teaching sample index is outside Train.")
    sample, target = dataset[index]
    image = np.asarray(sample).copy()
    label = int(np.asarray(target).reshape(-1)[0])
    return image, {"source": flag, "split": "train", "index": index,
                   "size": size, "class": info["label"][str(label)],
                   "archive_train_rows": len(dataset),
                   "source_version": medmnist.__version__}
