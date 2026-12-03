# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Case-disjoint data contracts, CT geometry and deterministic teaching phantoms."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

# ==================== 01. Source and split configuration =====================
SEED = 2026
PROFILES = {
    "synthetic": {"shape": [32, 64, 64], "cases": 30, "source": "synthetic_ellipsoids_v1"},
    "msd": {"shape": [64, 128, 128], "source": "MSD_Task09_Spleen"},
}

def cache_root(root, profile):
    """Local-only cache; separate source and working-grid profiles."""
    if profile not in PROFILES:
        raise ValueError(f"Unknown profile: {profile}")
    return Path(root) / "data" / "processed" / "mip03" / profile

def prepare_manifest(root, profile, seed=SEED):
    """Create one stable case split before slice/patch extraction.

    MSD's labelled training records are used; the challenge Test labels are
    unavailable. Case IDs are not independently verified patient identifiers.
    """
    cfg = dict(PROFILES[profile], profile=profile, seed=int(seed),
               target="binary foreground", axis_order="ZYX",
               independent_unit="synthetic case" if profile == "synthetic"
               else "source volume case", grid="working grid")
    if profile == "synthetic":
        ids = [f"phantom_{i:03d}" for i in range(cfg["cases"])]
        raw = None
    else:
        from monai.apps import DecathlonDataset
        raw = Path(root) / "data" / "raw" / "msd"
        raw.mkdir(parents=True, exist_ok=True)
        # The provider's labelled training cases are enumerated from dataset.json.
        if not (raw / "Task09_Spleen" / "dataset.json").is_file():
            DecathlonDataset(root_dir=str(raw), task="Task09_Spleen",
                             section="training", transform=None, download=True,
                             cache_rate=0.0)
        raw = raw / "Task09_Spleen"
        meta = json.loads((raw / "dataset.json").read_text())
        ids = sorted(Path(r["image"]).name.removesuffix(".nii.gz")
                     for r in meta["training"])
    if len(set(ids)) != len(ids) or len(ids) < 5:
        raise ValueError("Distinct source cases are required for independent splits.")
    rng = np.random.default_rng(seed)
    ordered = rng.permutation(ids).tolist()
    nv = max(1, round(len(ids) * .2))
    nt = max(1, round(len(ids) * .2))
    roles = {i: "test" if j < nt else "validation" if j < nt + nv else "train"
             for j, i in enumerate(ordered)}
    table = pd.DataFrame([{"case_id": i, "split": roles[i], "source": cfg["source"],
                           "target": cfg["target"]} for i in ids])
    validate_manifest(table, cfg)
    for case_id in ids:
        ensure_case(root, cfg, case_id, raw=raw)
    return table, cfg

def validate_manifest(table, cfg):
    needed = {"case_id", "split", "source", "target"}
    if not needed.issubset(table.columns) or table.case_id.duplicated().any():
        raise ValueError("Missing manifest fields or repeated source case.")
    if set(table.split) != {"train", "validation", "test"}:
        raise ValueError("Three non-empty case partitions are required.")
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

def read_msd(raw, case_id, shape):
    """Canonicalise orientation, verify original alignment, resample together.

    NIfTI XYZ is transposed to array ZYX; affine retains XYZ convention.
    A working-grid affine preserves the centre and extent of voxel centres.
    CT is clipped to a declared fixed soft-tissue window, not fitted on Test.
    """
    import nibabel as nib
    from nibabel.processing import resample_from_to
    i = nib.as_closest_canonical(nib.load(raw/"imagesTr"/f"{case_id}.nii.gz"))
    m = nib.as_closest_canonical(nib.load(raw/"labelsTr"/f"{case_id}.nii.gz"))
    # NIfTI spatial units must be explicit before claiming physical distances.
    iu,mu=i.header.get_xyzt_units()[0],m.header.get_xyzt_units()[0]
    if iu!="mm" or mu!="mm":
        raise ValueError(f"Unverified millimetre spatial units for {case_id}: {iu}, {mu}. Review source metadata before physical evaluation.")
    if i.shape != m.shape or not np.allclose(i.affine,m.affine,atol=1e-4):
        raise ValueError(f"Unaligned original image/mask: {case_id}")
    if len(i.shape)!=3 or any(n<2 for n in i.shape):
        raise ValueError("Expected non-degenerate scalar 3D volume.")
    target = tuple(reversed(shape))
    transform = np.eye(4)
    transform[:3,:3] = np.diag((np.asarray(i.shape)-1)/(np.asarray(target)-1))
    affine = i.affine @ transform
    image = resample_from_to(i,(target,affine),order=1).get_fdata()
    mask = resample_from_to(m,(target,affine),order=0).get_fdata()
    if not np.isin(mask,[0,1]).all():
        raise ValueError(f"Unexpected categorical labels: {case_id}")
    if not np.isfinite(image).all():
        raise ValueError("Non-finite intensity.")
    image = np.clip((image+150)/400,0,1)
    return image.T.astype(np.float32), mask.T.astype(np.uint8), affine

def ensure_case(root, cfg, case_id, raw=None):
    """Reconstruct a missing cache from the identical declared source only."""
    if Path(case_id).name!=case_id or case_id in ("",".",".."):
        raise ValueError("Invalid source-case identifier.")
    folder = cache_root(root,cfg["profile"])
    folder.mkdir(parents=True,exist_ok=True)
    path = folder/f"{case_id}.npz"
    if not path.is_file():
        if cfg["profile"]=="synthetic":
            x,y,a = phantom(case_id,cfg["shape"],cfg["seed"])
        else:
            raw = Path(raw or Path(root)/"data"/"raw"/"msd"/"Task09_Spleen")
            if not (raw/"imagesTr"/f"{case_id}.nii.gz").is_file():
                raise FileNotFoundError("MSD cache absent: restore allowed data or rerun MIP03.01 using the same profile.")
            x,y,a = read_msd(raw,case_id,cfg["shape"])
        temp=path.with_suffix(".tmp")
        with temp.open("wb") as f:
            np.savez_compressed(f,image=x,mask=y,affine=a,seed=cfg["seed"],
                                source=cfg["source"])
        temp.replace(path)
    with np.load(path,allow_pickle=False) as data:
        x,y,a = data["image"],data["mask"],data["affine"]
        if int(data["seed"])!=cfg["seed"] or str(data["source"])!=cfg["source"]:
            raise ValueError("Cache configuration differs; remove only the owned incompatible cache.")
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

def read_protocol(root, output_dir):
    from core.stage_outputs import ensure_stage_inputs
    paths=ensure_stage_inputs(output_dir,1,("01_case_manifest.csv","01_protocol.json"))
    table=pd.read_csv(paths[0],dtype={"case_id":str})
    cfg=json.loads(paths[1].read_text())
    validate_manifest(table,cfg)
    return table,cfg

def cases(root,table,cfg,split):
    for row in table[table.split==split].itertuples(index=False):
        yield row.case_id, *ensure_case(root,cfg,row.case_id)
