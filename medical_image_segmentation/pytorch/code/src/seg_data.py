# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Case-disjoint data contracts, CT geometry and deterministic teaching phantoms."""

from pathlib import Path
from hashlib import sha256
import json
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

# ==================== 01. Source and split configuration =====================
SEED = 2026
PROFILES = {
    "synthetic": {"shape": [32, 64, 64], "cases": 30, "source": "synthetic_ellipsoids_v1"},
    "msd": {"shape": [64, 128, 128], "source": "MSD_Task09_Spleen",
            "task": "Task09_Spleen", "window_hu": [-150, 250]},
    "msd_lung": {"shape": [96, 192, 192], "source": "MSD_Task06_Lung",
                 "task": "Task06_Lung", "window_hu": [-1000, 400]},
}

def cache_root(root, profile):
    """Local-only cache; separate source and working-grid profiles."""
    if profile not in PROFILES:
        raise ValueError(f"Unknown profile: {profile}")
    return Path(root) / "data" / "processed" / "mip03" / profile

def checkpoint_directory(root, profile):
    """Separate model state by dataset profile without moving the source data."""
    from core.checkpoint_paths import prepare_checkpoint_dir

    cache = cache_root(root, profile)
    return prepare_checkpoint_dir(
        Path(root) / "medical_image_segmentation" / "pytorch",
        cache / "refactored_checkpoints", group=None if profile == "msd" else profile,
    )


def grouped_case_split(ids, groups, seed):
    """Keep exact-image duplicates together before slice or patch extraction."""
    if len(ids) != len(set(ids)) or set(ids) != set(groups):
        raise ValueError("Expected distinct case identifiers and a group for each case.")
    unique = list(dict.fromkeys(groups[i] for i in sorted(ids)))
    if len(unique) < 5:
        raise ValueError("At least five distinct image groups are required.")
    ordered = np.random.default_rng(seed).permutation(unique).tolist()
    nv = max(1, round(len(unique) * .2))
    nt = max(1, round(len(unique) * .2))
    roles = {g: "test" if j < nt else "validation" if j < nt + nv else "train"
             for j, g in enumerate(ordered)}
    return {i: roles[groups[i]] for i in ids}


def prepare_manifest(root, profile, seed=SEED):
    """Create one stable case split before slice/patch extraction.

    MSD's labelled training records are used; the challenge Test labels are
    unavailable. Case IDs are not independently verified patient identifiers.
    """
    cfg = dict(PROFILES[profile], profile=profile, seed=int(seed),
               target="binary annotated lung tumour" if profile=="msd_lung" else "binary foreground", axis_order="ZYX",
               independent_unit="synthetic case" if profile == "synthetic"
               else "exact decoded-image group (source volumes; not verified patients)", grid="working grid")
    if profile == "synthetic":
        ids = [f"phantom_{i:03d}" for i in range(cfg["cases"])]
        raw = None
    else:
        from monai.apps import DecathlonDataset
        raw = Path(root) / "data" / "raw" / "msd"
        raw.mkdir(parents=True, exist_ok=True)
        # The provider's labelled training cases are enumerated from dataset.json.
        if not (raw / cfg["task"] / "dataset.json").is_file():
            DecathlonDataset(root_dir=str(raw), task=cfg["task"],
                             section="training", transform=None, download=True,
                             cache_rate=0.0)
        raw = raw / cfg["task"]
        meta = json.loads((raw / "dataset.json").read_text())
        if set(map(int,meta["labels"]))!={0,1}:
            raise ValueError("Expected the declared binary MSD target.")
        cfg["source_label_map"]=meta["labels"]
        ids = sorted(Path(r["image"]).name.removesuffix(".nii.gz")
                     for r in meta["training"])
    if len(set(ids)) != len(ids) or len(ids) < 5:
        raise ValueError("Distinct source cases are required for independent splits.")
    groups = {i: i for i in ids}
    if profile != "synthetic":
        import nibabel as nib
        for i in ids:
            image, _ = read_native_pair(raw, i)
            canonical = nib.as_closest_canonical(image)
            decoded = np.ascontiguousarray(canonical.get_fdata(dtype=np.float32))
            if not np.isfinite(decoded).all():
                raise ValueError(f"Non-finite native intensity: {i}")
            digest = sha256(str(decoded.shape).encode())
            digest.update(memoryview(decoded).cast("B"))
            groups[i] = digest.hexdigest()
    roles = grouped_case_split(ids, groups, seed)
    table = pd.DataFrame([{"case_id": i, "split": roles[i], "source": cfg["source"],
                           "target": cfg["target"], "exact_group": groups[i]} for i in ids])
    validate_manifest(table, cfg)
    for case_id in ids:
        ensure_case(root, cfg, case_id, raw=raw)
    return table, cfg

def restore_msd_source(root, table, cfg):
    """Restore the declared MSD source without creating or changing a split.

    Use the original provider route when absent. Native image/label pairs are
    required even if the working-grid cache already exists.
    """
    validate_manifest(table, cfg)
    if cfg["profile"] not in {"msd", "msd_lung"}:
        return
    if cfg["task"] != PROFILES[cfg["profile"]]["task"]:
        raise ValueError("MSD source task differs from the declared profile.")

    parent = Path(root) / "data" / "raw" / "msd"
    raw = parent / cfg["task"]
    metadata = raw / "dataset.json"
    downloaded = not metadata.is_file()
    if downloaded:
        from monai.apps import DecathlonDataset
        parent.mkdir(parents=True, exist_ok=True)
        print(f"Restoring {cfg['task']} from the MSD provider...", flush=True)
        DecathlonDataset(root_dir=str(parent), task=cfg["task"],
                         section="training", transform=None, download=True,
                         cache_rate=0.0)

    meta = json.loads(metadata.read_text())
    if meta["labels"] != cfg["source_label_map"]:
        raise ValueError("Restored MSD label map differs from the saved protocol.")
    ids = sorted(Path(row["image"]).name.removesuffix(".nii.gz")
                 for row in meta["training"])
    if ids != sorted(table.case_id.tolist()):
        raise ValueError("Restored MSD source cases differ from the saved manifest.")

    missing = [str(raw / folder / f"{case_id}.nii.gz")
               for case_id in ids for folder in ("imagesTr", "labelsTr")
               if not (raw / folder / f"{case_id}.nii.gz").is_file()]
    if missing:
        raise FileNotFoundError(
            f"Incomplete MSD source ({len(missing)} missing files). "
            f"Restore the original permitted source at {raw}; first missing: {missing[0]}"
        )

    # Confirm newly acquired images against the source identities recorded
    # when the split was frozen. This does not read or score Test masks.
    if downloaded:
        import nibabel as nib
        groups = table.set_index("case_id").exact_group.to_dict()
        for case_id in ids:
            image = nib.load(raw / "imagesTr" / f"{case_id}.nii.gz")
            canonical = nib.as_closest_canonical(image)
            decoded = np.ascontiguousarray(canonical.get_fdata(dtype=np.float32))
            if not np.isfinite(decoded).all():
                raise ValueError(f"Non-finite restored image: {case_id}")
            digest = sha256(str(decoded.shape).encode())
            digest.update(memoryview(decoded).cast("B"))
            if digest.hexdigest() != groups[case_id]:
                raise ValueError(f"Restored image differs from the saved manifest: {case_id}")
            del image, canonical, decoded
    print(f"MSD native source available: {len(ids)} case pairs; saved split unchanged.")
    print("Missing working-grid caches will be rebuilt on demand.")


def validate_manifest(table, cfg):
    needed = {"case_id", "split", "source", "target", "exact_group"}
    if not needed.issubset(table.columns) or table.case_id.duplicated().any():
        raise ValueError("Missing manifest fields or repeated source case.")
    if set(table.split) != {"train", "validation", "test"}:
        raise ValueError("Three non-empty case partitions are required.")
    if table.exact_group.isna().any() or (table.groupby("exact_group").split.nunique() > 1).any():
        raise ValueError("Missing exact-image group or duplicate image group crossing partitions.")
    if set(table.source) != {cfg["source"]} or set(table.target) != {cfg["target"]}:
        raise ValueError("Manifest source or target does not match configuration.")

# =============== 02. Synthetic volumes and aligned NIfTI grids ===============
def phantom(case_id, shape, seed=SEED):
    """Known binary reference, simulated heterogeneous intensity and noise."""
    index = int(case_id.rsplit("_", 1)[-1])
    rng = np.random.default_rng(seed + index)
    axes = np.meshgrid(*[np.linspace(-1, 1, n) for n in shape], indexing="ij")
    centre = rng.uniform(-.22, .22, 3)
    radii = rng.uniform(.20, .52, 3)
    distance = sum(((a-c)/r)**2 for a,c,r in zip(axes,centre,radii))
    mask = distance <= 1
    # A small disconnected object tests sensitivity, not clinical pathology.
    if index % 3 == 0:
        mask |= sum(((a-c)/.11)**2 for a,c in zip(axes,[.48,-.48,.42])) <= 1
    texture = .16 + .07 * axes[1] + .04 * np.sin(9 * axes[2])
    image = np.clip(texture + .53 * mask + rng.normal(0,.11,shape),0,1)
    affine = np.diag([1.2,1.2,2.5,1.])
    return image.astype(np.float32), mask.astype(np.uint8), affine

def read_native_pair(raw, case_id):
    """Validate source identity and native geometry before canonicalisation."""
    import nibabel as nib
    i = nib.load(raw/"imagesTr"/f"{case_id}.nii.gz")
    m = nib.load(raw/"labelsTr"/f"{case_id}.nii.gz")
    iu, mu = i.header.get_xyzt_units()[0], m.header.get_xyzt_units()[0]
    if iu != "mm" or mu != "mm":
        raise ValueError(f"Unverified millimetre spatial units for {case_id}: {iu}, {mu}. Review source metadata before physical evaluation.")
    if len(i.shape) != 3 or any(n < 2 for n in i.shape) or i.shape != m.shape:
        raise ValueError(f"Invalid or unaligned native image/mask shape: {case_id}")
    if not np.allclose(i.affine, m.affine, atol=1e-4, rtol=0):
        raise ValueError(f"Unaligned native image/mask affine: {case_id}")
    spacing_zyx(i.affine)
    spacing_zyx(m.affine)
    return i, m


def read_msd(raw, case_id, shape, window=(-150,250)):
    """Canonicalise orientation, verify original alignment, resample together.

    NIfTI XYZ is transposed to array ZYX; affine retains XYZ convention.
    A working-grid affine preserves the centre and extent of voxel centres.
    CT is clipped to a declared fixed soft-tissue window, not fitted on Test.
    """
    import nibabel as nib
    from nibabel.processing import resample_from_to
    native_i, native_m = read_native_pair(raw, case_id)
    native_labels = np.asarray(native_m.dataobj)
    if not np.isin(native_labels, [0, 1]).all() or not native_labels.any():
        raise ValueError(f"Invalid or empty native binary annotation: {case_id}")
    del native_labels
    i = nib.as_closest_canonical(native_i)
    m = nib.as_closest_canonical(native_m)
    if i.shape != m.shape or not np.allclose(i.affine, m.affine, atol=1e-4, rtol=0):
        raise ValueError(f"Unaligned canonical image/mask: {case_id}")
    target = tuple(reversed(shape))
    transform = np.eye(4)
    transform[:3,:3] = np.diag((np.asarray(i.shape)-1)/(np.asarray(target)-1))
    affine = i.affine @ transform
    image = resample_from_to(i,(target,affine),order=1).get_fdata(dtype=np.float32)
    mask = resample_from_to(m,(target,affine),order=0).get_fdata(dtype=np.float32)
    if not np.isin(mask,[0,1]).all():
        raise ValueError(f"Unexpected categorical labels: {case_id}")
    if not np.isfinite(image).all():
        raise ValueError("Non-finite intensity.")
    lo,hi=map(float,window)
    if not lo<hi:raise ValueError("Invalid fixed CT window.")
    image = np.clip((image-lo)/(hi-lo),0,1)
    return image.T.astype(np.float32), mask.T.astype(np.uint8), affine

def ensure_case(root, cfg, case_id, raw=None):
    """Reconstruct a missing cache from the identical declared source only."""
    if Path(case_id).name!=case_id or case_id in ("",".",".."):
        raise ValueError("Invalid source-case identifier.")
    folder = cache_root(root,cfg["profile"])
    folder.mkdir(parents=True,exist_ok=True)
    path = folder/f"{case_id}.npz"
    window = cfg.get("window_hu", [])
    refresh = True
    if path.is_file():
        with np.load(path, allow_pickle=False) as data:
            x, y, a = data["image"], data["mask"], data["affine"]
            previous_window = (data["window_hu"].tolist() if "window_hu" in data
                               else PROFILES[cfg["profile"]].get("window_hu", []))
            refresh = (str(data["source"]) != cfg["source"] or x.shape != tuple(cfg["shape"])
                       or previous_window != list(window)
                       or (cfg["profile"] == "synthetic" and int(data["seed"]) != cfg["seed"]))
    if refresh:
        if cfg["profile"]=="synthetic":
            x,y,a = phantom(case_id,cfg["shape"],cfg["seed"])
        else:
            raw = Path(raw or Path(root)/"data"/"raw"/"msd"/cfg.get("task","Task09_Spleen"))
            if not (raw/"imagesTr"/f"{case_id}.nii.gz").is_file():
                raise FileNotFoundError("MSD cache absent: restore allowed data or rerun MIP03.01 using the same profile.")
            x,y,a = read_msd(raw,case_id,cfg["shape"],cfg.get("window_hu",[-150,250]))
        temp=path.with_suffix(".tmp")
        with temp.open("wb") as f:
            np.savez_compressed(f,image=x,mask=y,affine=a,seed=cfg["seed"],
                                source=cfg["source"], window_hu=window)
        temp.replace(path)
    if x.shape!=tuple(cfg["shape"]) or y.shape!=x.shape or not np.isin(y,[0,1]).all():
        raise ValueError(f"Invalid aligned cache: {case_id}")
    if not np.isfinite(x).all() or a.shape!=(4,4) or not np.isfinite(a).all():
        raise ValueError(f"Invalid intensity/geometry: {case_id}")
    return x,y,a

def spacing_zyx(affine):
    """Physical axis lengths; reject shear for Euclidean EDT distances."""
    mat = np.asarray(affine)[:3,:3]
    spacing = np.linalg.norm(mat,axis=0)
    if np.any(spacing<=0) or not np.isfinite(spacing).all():
        raise ValueError("Invalid voxel spacing.")
    basis = mat/spacing
    if not np.allclose(basis.T@basis,np.eye(3),atol=1e-4):
        raise ValueError("Sheared grid: Euclidean spacing-only distances invalid.")
    return spacing[::-1]

def reproject_mask(mask, working_affine, native_shape_xyz, native_affine):
    """Map a hard ZYX mask to the native XYZ grid, returning a ZYX mask.

    Pullback: i_work = inverse(A_work) @ A_native @ i_native.
    Nearest-neighbour interpolation preserves labels; outside voxel support
    the label is background. Both affines describe XYZ coordinates in mm.
    """
    mask = np.asarray(mask)
    if mask.ndim != 3 or not np.isin(mask, [0, 1]).all():
        raise ValueError("Expected a binary ZYX working-grid mask.")
    shape = tuple(native_shape_xyz)
    if len(shape) != 3 or any(n < 1 or int(n) != n for n in shape):
        raise ValueError("Invalid native XYZ shape.")
    work = np.asarray(working_affine, float)
    native = np.asarray(native_affine, float)
    for a in (work, native):
        if a.shape != (4, 4) or not np.isfinite(a).all() or not np.allclose(a[3], [0, 0, 0, 1]):
            raise ValueError("Invalid homogeneous voxel-to-world affine.")
        spacing_zyx(a)
    mapping = np.linalg.solve(work, native)
    result = ndi.affine_transform(mask.transpose(2, 1, 0).astype(np.uint8),
                                  mapping[:3, :3], offset=mapping[:3, 3],
                                  output_shape=tuple(map(int, shape)), order=0,
                                  mode="grid-constant", cval=0, prefilter=False)
    return result.transpose(2, 1, 0)


def native_mask_metrics(root, cfg, case_id, mask, working_affine):
    """Secondary native-grid evidence for the authorised MSD route only."""
    if cfg["profile"] not in {"msd","msd_lung"}:
        return {}
    from seg_metrics import binary_metrics
    raw = Path(root)/"data"/"raw"/"msd"/cfg.get("task","Task09_Spleen")
    _, label = read_native_pair(raw, case_id)
    truth = np.asarray(label.dataobj).transpose(2, 1, 0)
    if not np.isin(truth, [0, 1]).all() or not truth.any():
        raise ValueError(f"Invalid or empty native reference: {case_id}")
    restored = reproject_mask(mask, working_affine, label.shape, label.affine)
    spacing = spacing_zyx(label.affine)
    m = binary_metrics(truth, restored, spacing)
    voxel_ml = float(np.prod(spacing))/1000
    reference_ml = m["reference_size"] * voxel_ml
    prediction_ml = m["prediction_size"] * voxel_ml
    return {"native_dice": m["dice"], "native_iou": m["iou"],
            "native_precision": m["precision"], "native_sensitivity": m["sensitivity"],
            "native_hd95_mm": m["hd95"], "native_assd_mm": m["assd"],
            "native_reference_ml": reference_ml, "native_prediction_ml": prediction_ml,
            "native_absolute_volume_error_ml": abs(prediction_ml-reference_ml),
            "native_relative_volume_error": (prediction_ml-reference_ml)/reference_ml,
            "native_empty_prediction": m["empty_prediction"],
            "native_shape_zyx": tuple(truth.shape),
            "native_spacing_zyx_mm": tuple(float(s) for s in spacing)}


def read_protocol(root, output_dir):
    from core.stage_outputs import ensure_stage_inputs
    paths=ensure_stage_inputs(output_dir,1,("01_case_manifest.csv","01_configuration.csv"))
    table=pd.read_csv(paths[0],dtype={"case_id":str})
    from seg_csv import read_metadata
    cfg = read_metadata(paths[1])["protocol"]
    validate_manifest(table,cfg)
    return table,cfg

def cases(root,table,cfg,split):
    for row in table[table.split==split].itertuples(index=False):
        yield row.case_id, *ensure_case(root,cfg,row.case_id)



def restore_stage_weights(source, target, record):
    """Install a matching upstream model only after verifying its recorded digest."""
    from hashlib import sha256
    from shutil import copyfileobj
    from tempfile import NamedTemporaryFile

    expected = record["checkpoint_sha256"]

    def matches(path):
        if not path.is_file():
            return False
        digest = sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest() == expected

    if matches(target):
        return
    if not source.is_file():
        raise FileNotFoundError(f"Restore matching weights for {target.name} or rerun its stage.")
    with NamedTemporaryFile(dir=target.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with source.open("rb") as src, temporary.open("wb") as dst:
            copyfileobj(src, dst)
        if not matches(temporary):
            raise ValueError(f"Imported weights differ from the recorded fit: {source.name}")
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
