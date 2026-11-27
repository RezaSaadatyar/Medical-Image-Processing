# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Official MSD acquisition, canonical geometry and paired resampling."""

from collections import defaultdict
from hashlib import md5, sha256
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
from urllib.request import Request, urlopen

import nibabel as nib
from nibabel.processing import resample_from_to
import numpy as np

from volume_config import SOURCE_URL, SOURCE_MD5, SHAPE_XYZ, SEED, protocol

# ===================== 01. Acquire the Official Archive ======================
def digest(path):
    d = md5()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            d.update(block)
    return d.hexdigest()

def acquire(cache):
    target = cache/"source"/"Task09_Spleen.tar"
    if target.is_file():
        if digest(target)!=SOURCE_MD5:
            raise ValueError("Cached archive does not match MONAI published MD5.")
        return target
    tmp = target.with_suffix(".part")
    try:
        req = Request(SOURCE_URL,headers={"User-Agent":"MedicalImagingResearch/1.0"})
        with urlopen(req,timeout=120) as src,tmp.open("wb") as out:
            shutil.copyfileobj(src,out)
        if digest(tmp)!=SOURCE_MD5:
            raise ValueError("Archive does not match MONAI published MD5.")
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)
    return target

def unpack_labelled(archive,cache):
    """Use only manifest-listed training pairs; do not extract challenge Test."""
    with tarfile.open(archive,"r:*") as tar:
        members = {}
        for m in tar.getmembers():
            if m.isfile():
                key = PurePosixPath(m.name).as_posix().lstrip("./")
                if key in members:
                    raise ValueError("Duplicate archive member.")
                members[key] = m
        configs = [k for k in members if k.endswith("/dataset.json")]
        if len(configs)!=1:
            raise ValueError("Expected one dataset.json.")
        key = configs[0]
        metadata = json.load(tar.extractfile(members[key]))
        prefix = key.rsplit("/",1)[0]
        if {str(k) for k in metadata["labels"]}!={"0","1"}:
            raise ValueError("Expected binary spleen labels.")
        rows = []
        for item in metadata["training"]:
            paths = {}
            for role,folder in (("image","imagesTr"),("label","labelsTr")):
                name = PurePosixPath(item[role]).name
                if not name.endswith(".nii.gz"):
                    raise ValueError("Unexpected NIfTI filename.")
                src = prefix+"/"+folder+"/"+name
                if src not in members:
                    raise FileNotFoundError(src)
                dest = cache/"source"/folder/name
                dest.parent.mkdir(parents=True,exist_ok=True)
                if not dest.is_file() or dest.stat().st_size!=members[src].size:
                    temp = dest.with_suffix(".part")
                    with tar.extractfile(members[src]) as f,temp.open("wb") as out:
                        shutil.copyfileobj(f,out)
                    temp.replace(dest)
                paths[role] = str(dest.relative_to(cache))
            if Path(paths["image"]).name!=Path(paths["label"]).name:
                raise ValueError("Image and label identity mismatch.")
            rows.append({"case_id":Path(paths["image"]).name.removesuffix(".nii.gz"),**paths})
    if len(rows)!=len({r["case_id"] for r in rows}):
        raise ValueError("Duplicate labelled volume identities.")
    return sorted(rows,key=lambda r:r["case_id"]), metadata

# ================ 02. Validate Native and Canonical Geometry =================
def spacing_mm(affine):
    matrix = np.asarray(affine,float)[:3,:3]
    spacing = np.linalg.norm(matrix,axis=0)
    if not np.isfinite(affine).all() or (spacing<=0).any():
        raise ValueError("Invalid spatial geometry.")
    direction = matrix/spacing
    if not np.allclose(direction.T@direction,np.eye(3),atol=1e-4):
        raise ValueError("Sheared grid requires a different physical-distance method.")
    return spacing

def read_pair(cache,row):
    image = nib.load(cache/row["image"])
    label = nib.load(cache/row["label"])
    if len(image.shape)!=3 or image.shape!=label.shape or not np.allclose(
            image.affine,label.affine,atol=1e-4):
        raise ValueError(f"Image/label geometry mismatch: {row['case_id']}")
    # MSD uses NIfTI spatial coordinates in mm; reject explicit incompatible units.
    for source in (image,label):
        if source.header.get_xyzt_units()[0] not in ("mm","unknown"):
            raise ValueError("Unexpected spatial units.")
    spacing_mm(image.affine)
    x = image.get_fdata(dtype=np.float32)
    y = label.get_fdata(dtype=np.float32)
    if not np.isfinite(x).all() or not np.isin(y,[0,1]).all() or not y.any():
        raise ValueError("Invalid CT values or spleen annotation.")
    return image,label,x,y.astype(np.uint8)

def prepared_affine(canonical,shape=SHAPE_XYZ):
    if min(canonical.shape)<2:
        raise ValueError("All volume dimensions must exceed one.")
    scale = (np.asarray(canonical.shape)-1)/(np.asarray(shape)-1)
    transform = np.diag([*scale,1.])
    return canonical.affine@transform

def prepare_pair(image,label):
    canonical = nib.as_closest_canonical(image)
    affine = prepared_affine(canonical)
    target = (SHAPE_XYZ,affine)
    image = resample_from_to(canonical,target,order=1,cval=-150.)
    label = resample_from_to(label,target,order=0,cval=0.)
    x = ((np.clip(image.get_fdata(dtype=np.float32),-150,250)+150)/400)
    y = label.get_fdata(dtype=np.float32).astype(np.uint8)
    if not np.isfinite(x).all() or not y.any():
        raise ValueError("Invalid or empty prepared volume.")
    # Network tensors use [D,H,W] = [z,y,x].
    return np.ascontiguousarray(x.transpose(2,1,0)),np.ascontiguousarray(y.transpose(2,1,0)),affine

# ============ 03. Group Before Training and Save Current Manifest ============
def partition(groups):
    keys = sorted(groups)
    rng = np.random.default_rng(SEED)
    rng.shuffle(keys)
    a,b = int(.70*len(keys)),int(.85*len(keys))
    if not 0<a<b<len(keys):
        raise ValueError("Insufficient independent volume groups.")
    return {key:split for split,subset in (
        ("train",keys[:a]),("val",keys[a:b]),("test",keys[b:])) for key in subset}

def prepare_source(cache,output_dir):
    rows,meta = unpack_labelled(acquire(cache),cache)
    groups = defaultdict(list)
    for row in rows:
        image,label,x,y = read_pair(cache,row)
        canonical = nib.as_closest_canonical(image)
        c = canonical.get_fdata(dtype=np.float32)
        key = sha256(str(c.shape).encode()+np.ascontiguousarray(c).tobytes()).hexdigest()
        groups[key].append(row["case_id"])
        row["exact_group"] = key
        prepared,mask,affine = prepare_pair(image,label)
        filename = row["case_id"]+".npz"
        tmp = cache/"prepared"/(filename+".tmp")
        with tmp.open("wb") as out:
            np.savez_compressed(out,image=prepared,mask=mask,affine=affine)
        tmp.replace(cache/"prepared"/filename)
        row.update(file=filename,native_shape_xyz=list(image.shape),
                   native_spacing_xyz=spacing_mm(image.affine).tolist(),
                   prepared_spacing_xyz=spacing_mm(affine).tolist(),
                   native_spleen_ml=float(y.sum()*abs(np.linalg.det(image.affine[:3,:3]))/1000),
                   prepared_foreground_voxels=int(mask.sum()))
    split = partition(groups)
    for row in rows:
        row["split"] = split[row["exact_group"]]
    path = output_dir/"01_volume_manifest.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps({"protocol":protocol(),"cases":rows,
                                "source_metadata":{k:meta.get(k) for k in (
                                    "name","reference","licence","labels","numTraining","numTest")}},
                               indent=2))
    temp.replace(path)
    return rows

def load_manifest(cache,output_dir):
    path = output_dir/"01_volume_manifest.json"
    if not path.is_file():
        raise FileNotFoundError("Run Notebook 01 to create the volume manifest.")
    data = json.loads(path.read_text())
    if data["protocol"]!=protocol():
        raise ValueError("Current settings differ from saved protocol.")
    rows = data["cases"]
    if len({r["case_id"] for r in rows})!=len(rows):
        raise ValueError("Duplicate case identities.")
    groups = defaultdict(set)
    for r in rows:
        groups[r["exact_group"]].add(r["split"])
        if not all((cache/path).is_file() for path in (r["image"],r["label"],
                                                       "prepared/"+r["file"])):
            raise FileNotFoundError("Restore the runtime cache or run Notebook 01.")
    if set(r["split"] for r in rows)!={"train","val","test"} or any(
            len(s)!=1 for s in groups.values()):
        raise ValueError("Invalid partition or duplicate crossing splits.")
    return rows

def select_split(rows,split):
    return [r for r in rows if r["split"]==split]

def load_prepared(cache,row):
    with np.load(cache/"prepared"/row["file"],allow_pickle=False) as f:
        x,y,a = f["image"],f["mask"],f["affine"]
    if x.shape!=tuple(reversed(SHAPE_XYZ)) or y.shape!=x.shape:
        raise ValueError("Prepared grid differs from protocol.")
    return x,y,a

def native_prediction(prepared,affine,native_label):
    """Reproject hard labels to the native reference grid, no fitted transform."""
    img = nib.Nifti1Image(np.asarray(prepared,np.uint8).transpose(2,1,0),affine)
    native = resample_from_to(img,(native_label.shape,native_label.affine),
                              order=0,cval=0)
    return np.asarray(native.dataobj,dtype=np.uint8)
