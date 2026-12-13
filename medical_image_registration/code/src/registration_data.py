# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Acquire paired CT scans and masks, preserve physical geometry and split cases."""

from hashlib import md5
import json
from pathlib import Path
import re
import shutil
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np
import SimpleITK as sitk

from registration_config import SOURCE_URL, SOURCE_MD5, SIZE_XYZ, SEED, protocol

# ===================== 01. Official Archive Acquisition ======================
def archive_digest(path):
    digest = md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def acquire(cache):
    archive = cache / "source" / "training.zip"
    if not archive.is_file():
        temporary = archive.with_suffix(".part")
        try:
            request = Request(SOURCE_URL, headers={"User-Agent": "MedicalImagingResearch/1.0"})
            with urlopen(request, timeout=120) as response, temporary.open("wb") as out:
                shutil.copyfileobj(response, out)
            if archive_digest(temporary) != SOURCE_MD5:
                raise ValueError("Archive differs from the Zenodo published MD5.")
            temporary.replace(archive)
        finally:
            temporary.unlink(missing_ok=True)
    elif archive_digest(archive) != SOURCE_MD5:
        raise ValueError("Cached archive checksum differs; inspect and replace it explicitly.")
    return archive

def source_records(archive):
    """Recognise the documented scans/ and lungMasks/ case-phase files."""
    records = {}
    with ZipFile(archive) as z:
        for member in z.namelist():
            path = Path(member)
            if path.parent.name.lower() not in {"scans", "lungmasks"}:
                continue
            match = re.fullmatch(r"case_(\d+)_(insp|exp)\.nii\.gz", path.name)
            if not match:
                continue
            case, phase = int(match.group(1)), match.group(2)
            key = (path.parent.name.lower(), phase)
            case_files = records.setdefault(case, {})
            if key in case_files:
                raise ValueError(f"Repeated file for case {case}: {key}")
            case_files[key] = member
    needed = {(folder, phase) for folder in ("scans", "lungmasks")
              for phase in ("insp", "exp")}
    if not records or any(set(r) != needed for r in records.values()):
        raise ValueError("Expected complete scan/mask inspiration/expiration pairs.")
    return records

def extract_case(archive, cache, case, members):
    files = {}
    with ZipFile(archive) as z:
        for key, member in members.items():
            target = cache / "source" / f"case_{case:03d}_{key[0]}_{key[1]}.nii.gz"
            if not target.is_file():
                tmp = target.with_suffix(".part")
                with z.open(member) as src, tmp.open("wb") as out:
                    shutil.copyfileobj(src, out)
                tmp.replace(target)
            files[key] = target
    return files

# =================== 02. Physical Geometry and Resampling ====================
def same_geometry(a, b):
    return (a.GetSize() == b.GetSize()
            and np.allclose(a.GetSpacing(), b.GetSpacing(), atol=1e-5, rtol=0)
            and np.allclose(a.GetOrigin(), b.GetOrigin(), atol=1e-4, rtol=0)
            and np.allclose(a.GetDirection(), b.GetDirection(), atol=1e-5, rtol=0))


def mask_origin_offset(scan, mask):
    """Confirm the scan and label represent the same native voxel lattice.

    The released inspiration masks can have a subvoxel origin offset. A scan
    voxel centre must still map to the same nearest mask index. Keep the
    individual headers when sampling both into the prepared physical grid.
    """
    if (scan.GetDimension() != 3 or mask.GetDimension() != 3
            or scan.GetSize() != mask.GetSize()
            or not np.allclose(scan.GetSpacing(), mask.GetSpacing(), atol=1e-5, rtol=0)
            or not np.allclose(scan.GetDirection(), mask.GetDirection(), atol=1e-5, rtol=0)):
        raise ValueError("Scan and mask have different native dimensions, spacing or direction.")
    offset = np.asarray(scan.TransformPhysicalPointToContinuousIndex(mask.GetOrigin()))
    if not np.isfinite(offset).all() or np.any(np.abs(offset) >= .5):
        raise ValueError("Mask origin shifts native voxel correspondence by at least half a voxel.")
    return offset

def reference_grid(fixed):
    """Retain the first/last voxel centre extent, origin and direction."""
    if fixed.GetDimension() != 3 or min(fixed.GetSize()) < 2:
        raise ValueError("Expected a three-dimensional scan.")
    old = np.asarray(fixed.GetSize())
    spacing = np.asarray(fixed.GetSpacing()) * (old-1)/(np.array(SIZE_XYZ)-1)
    if not np.isfinite(spacing).all() or (spacing <= 0).any():
        raise ValueError("Invalid voxel spacing.")
    direction = np.asarray(fixed.GetDirection()).reshape(3,3)
    if not np.allclose(direction.T @ direction, np.eye(3), atol=1e-4):
        raise ValueError("Expected an orthonormal physical direction matrix.")
    ref = sitk.Image(list(SIZE_XYZ), sitk.sitkFloat32)
    ref.SetSpacing(tuple(spacing))
    ref.SetOrigin(fixed.GetOrigin())
    ref.SetDirection(fixed.GetDirection())
    return ref

def ct_scale(array):
    x = np.asarray(array, np.float32)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite CT intensity.")
    return (np.clip(x, -1000, 400)+1000)/1400

def prepare_case(files):
    scans = {phase: sitk.ReadImage(str(files["scans", phase]))
             for phase in ("exp", "insp")}
    masks = {phase: sitk.ReadImage(str(files["lungmasks", phase]))
             for phase in ("exp", "insp")}
    offsets = {phase: mask_origin_offset(scans[phase], masks[phase]) for phase in scans}
    fixed = scans["exp"]
    # The challenge distributes affinely pre-aligned common grids. Do not
    # silently assume that differently oriented physical domains coincide.
    if not same_geometry(fixed, scans["insp"]):
        raise ValueError("Source pair does not have matching physical geometry.")
    ref = reference_grid(fixed)
    identity = sitk.Transform(3, sitk.sitkIdentity)
    result = {}
    for phase, name in (("exp", "fixed"), ("insp", "moving")):
        image = sitk.Resample(scans[phase], ref, identity, sitk.sitkLinear,
                              -1000., sitk.sitkFloat32)
        mask = sitk.Resample(masks[phase], ref, identity, sitk.sitkNearestNeighbor,
                             0, masks[phase].GetPixelID())
        result[name] = ct_scale(sitk.GetArrayFromImage(image))
        result[name+"_mask"] = (sitk.GetArrayFromImage(mask)>0).astype(np.uint8)
        if not result[name+"_mask"].any():
            raise ValueError("Prepared lung mask is empty.")
    result.update(spacing_xyz=np.array(ref.GetSpacing()),
                  origin_xyz=np.array(ref.GetOrigin()),
                  direction=np.array(ref.GetDirection()),
                  fixed_mask_origin_offset_xyz=offsets["exp"],
                  moving_mask_origin_offset_xyz=offsets["insp"],
                  original_size_xyz=np.array(fixed.GetSize()),
                  original_spacing_xyz=np.array(fixed.GetSpacing()))
    return result

# ================= 03. Fixed Case-Level Partition and Cache ==================
def partition_cases(cases):
    cases = np.array(sorted(cases), dtype=int)
    rng = np.random.default_rng(SEED)
    rng.shuffle(cases)
    a, b = int(.70*len(cases)), int(.85*len(cases))
    if not 0 < a < b < len(cases):
        raise ValueError("Insufficient paired cases.")
    return {int(case): split for split, subset in (
        ("train", cases[:a]), ("val", cases[a:b]), ("test", cases[b:]))
        for case in subset}

def prepare_source(cache, output_dir):
    archive = acquire(cache)
    records = source_records(archive)
    splits = partition_cases(records)
    rows = []
    for case, members in sorted(records.items()):
        files = extract_case(archive, cache, case, members)
        try:
            result = prepare_case(files)
        except ValueError as exc:
            raise ValueError(f"Case {case}: {exc}") from exc
        filename = f"case_{case:03d}.npz"
        temp = cache / "prepared" / (filename + ".tmp")
        with temp.open("wb") as out:
            np.savez_compressed(out, **result)
        temp.replace(cache / "prepared" / filename)
        rows.append({"case_id": case, "split": splits[case], "file": filename,
                     "original_size_xyz": result["original_size_xyz"].tolist(),
                     "original_spacing_xyz": result["original_spacing_xyz"].tolist(),
                     "prepared_spacing_xyz": result["spacing_xyz"].tolist(),
                     "fixed_mask_origin_offset_xyz_voxels": result["fixed_mask_origin_offset_xyz"].tolist(),
                     "moving_mask_origin_offset_xyz_voxels": result["moving_mask_origin_offset_xyz"].tolist(),
                     "fixed_mask_voxels": int(result["fixed_mask"].sum()),
                     "moving_mask_voxels": int(result["moving_mask"].sum())})
    path = output_dir / "01_case_manifest.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps({"protocol": protocol(), "cases": rows}, indent=2))
    temp.replace(path)
    return rows

def load_manifest(cache, output_dir):
    path = output_dir / "01_case_manifest.json"
    if not path.is_file():
        raise FileNotFoundError("Run Notebook 01 to create the case manifest.")
    obj = json.loads(path.read_text())
    saved = obj["protocol"]
    for key in ("programme", "source", "size_xyz", "fixed", "moving", "ct_clip", "seed", "split"):
        if saved.get(key) != protocol()[key]:
            raise ValueError(f"Manifest differs in {key}; regenerate Notebook 01.")
    rows = obj["cases"]
    if len({r["case_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate case identity.")
    if set(r["split"] for r in rows) != {"train", "val", "test"}:
        raise ValueError("Incomplete partitions.")
    if any(not (cache/"prepared"/r["file"]).is_file() for r in rows):
        raise FileNotFoundError("Prepared volumes missing; restore cache or run 01.")
    return rows

def select_split(rows, split):
    return [r for r in rows if r["split"] == split]

def load_case(cache, row):
    with np.load(cache/"prepared"/row["file"], allow_pickle=False) as f:
        d = {k: f[k] for k in f.files}
    for key in ("fixed", "moving", "fixed_mask", "moving_mask"):
        if d[key].shape != tuple(reversed(SIZE_XYZ)):
            raise ValueError("Prepared array does not match configured grid.")
    from registration_geometry import case_affine
    case_affine(d)
    for key in ("fixed", "moving"):
        if not np.isfinite(d[key]).all():
            raise ValueError(f"Non-finite {key} image.")
    for key in ("fixed_mask", "moving_mask"):
        if not np.isin(d[key], [0, 1]).all() or not d[key].any():
            raise ValueError(f"Invalid binary reference mask: {key}")
    return d

def as_sitk(array, case):
    image = sitk.GetImageFromArray(array)
    image.SetSpacing(tuple(case["spacing_xyz"]))
    image.SetOrigin(tuple(case["origin_xyz"]))
    image.SetDirection(tuple(case["direction"]))
    return image

