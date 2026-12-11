# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Read the official CAMUS NIfTI re-release and maintain source patient partitions."""

import gzip
from hashlib import sha256
import json
from pathlib import PurePosixPath
import re
import shutil
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader

from temporal_config import SOURCE, SIZE, FRAMES, BATCH, SEED, protocol

# ================== 01. Archive and Official Patient Splits ==================
def acquire(cache):
    path = cache/"source"/"CAMUS_public.zip"
    if path.is_file():
        with ZipFile(path) as z:
            if not z.namelist():
                raise ValueError("Empty cached archive.")
        return path
    tmp = path.with_suffix(".part")
    try:
        req = Request(SOURCE, headers={"User-Agent":"MedicalImagingResearch/1.0"})
        with urlopen(req,timeout=180) as src,tmp.open("wb") as out:
            shutil.copyfileobj(src,out)
        with ZipFile(tmp) as z:
            if not z.namelist():
                raise ValueError("Empty source archive.")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path

def source_splits(z):
    mapping = {}
    for split,suffix in (("train","training"),("val","validation"),("test","testing")):
        names = [n for n in z.namelist()
                 if PurePosixPath(n).name == f"subgroup_{suffix}.txt"]
        if len(names)!=1:
            raise ValueError(f"Missing or ambiguous official {split} subgroup.")
        raw = z.read(names[0]).decode("utf-8-sig")
        ids = re.findall(r"\bpatient\d{4}\b",raw)
        if not ids or len(set(ids))!=len(ids):
            raise ValueError(f"Invalid official {split} subgroup identifiers.")
        for patient in ids:
            if patient in mapping:
                raise ValueError("Patient occurs in multiple official splits.")
            mapping[patient]=split
    return mapping

def parse_cfg(raw):
    cfg = {}
    for line in raw.decode("utf-8-sig").splitlines():
        if ":" in line and not line.lstrip().startswith("#"):
            key,val = line.split(":",1)
            cfg[key.strip().lower()] = val.strip()
    ef = [float(cfg[k]) for k in ("ef","lvef") if k in cfg]
    if not ef or not np.isfinite(ef).all() or not np.allclose(ef,ef[0]) or not 0<=ef[0]<=100:
        raise ValueError("Missing or inconsistent reference EF.")
    n = int(cfg["nbframe"])
    if n<2:
        raise ValueError("Expected a temporal sequence.")
    fps = float(cfg.get("framerate","nan"))
    if not np.isfinite(fps) or fps<=0:
        fps = None
    return ef[0], n, fps, cfg.get("imagequality","Unknown")

# ==================== 02. Temporal and Spatial Resampling ====================
def indices_for_frames(n,frames=FRAMES):
    if n<2 or frames<2:
        raise ValueError("Expected at least two frames.")
    return np.linspace(0,n-1,frames)

def prepare_cine(array,n):
    # NIfTI half-sequence is x,y,t. The third axis is not anatomical depth.
    x = np.asarray(array,dtype=np.float32)
    if x.ndim!=3 or x.shape[-1]!=n or min(x.shape[:2])<2:
        raise ValueError(f"Unexpected x,y,t source shape {x.shape}; NbFrame={n}.")
    if not np.isfinite(x).all() or x.min()<0 or x.max()>255:
        raise ValueError("Expected finite source intensities in [0,255].")
    resized = np.stack([np.asarray(Image.fromarray(x[:,:,t].T).resize(
        (SIZE,SIZE),Image.Resampling.BILINEAR),dtype=np.float32)/255.
        for t in range(n)])
    positions = indices_for_frames(n)
    lo = np.floor(positions).astype(int)
    hi = np.ceil(positions).astype(int)
    a = (positions-lo).astype(np.float32)[:,None,None]
    frames = (1-a)*resized[lo]+a*resized[hi]
    return frames.astype(np.float32),positions

def prepare_source(cache,output_dir):
    import nibabel as nib

    archive = acquire(cache)
    rows=[]
    with ZipFile(archive) as z:
        splits=source_splits(z)
        names={}
        for member in z.namelist():
            path=PurePosixPath(member)
            if path.parent.name in splits and path.name in (
                    "Info_4CH.cfg",f"{path.parent.name}_4CH_half_sequence.nii.gz"):
                key=(path.parent.name,path.name)
                if key in names:
                    raise ValueError(f"Duplicate archive member: {key}")
                names[key]=member
        exact={}
        for patient,split in sorted(splits.items()):
            ef,n,fps,quality=parse_cfg(z.read(names[patient,"Info_4CH.cfg"]))
            key=patient+"_4CH_half_sequence.nii.gz"
            image=nib.Nifti1Image.from_bytes(gzip.decompress(z.read(names[patient,key])))
            array=image.get_fdata(dtype=np.float32)
            hash_value=sha256(str(array.shape).encode()+np.ascontiguousarray(array).tobytes()).hexdigest()
            if hash_value in exact and exact[hash_value]!=split:
                raise ValueError("Exact duplicate cine crosses official patient splits.")
            exact[hash_value]=split
            frames,positions=prepare_cine(array,n)
            dest=cache/"prepared"/f"{patient}.npz"
            temp=dest.with_suffix(".tmp")
            with temp.open("wb") as f:
                np.savez_compressed(f,frames=frames,positions=positions)
            temp.replace(dest)
            rows.append({"patient_id":patient,"split":split,"ef":ef,"frames":n,
                         "fps":fps,"quality":quality,"shape_xy":list(array.shape[:2]),
                         "file":dest.name,"exact_sha256":hash_value})
    path=cache/"01_cine_manifest.json"
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps({"protocol":protocol(),"rows":rows},indent=2))
    temp.replace(path)
    return rows

# ==================== 03. Named Manifest and Model Inputs ====================
def load_manifest(cache,output_dir):
    path=cache/"01_cine_manifest.json"
    if not path.is_file():
        raise FileNotFoundError("Run Notebook 01 or restore the private cine manifest.")
    obj=json.loads(path.read_text())
    if obj["protocol"]!=protocol():
        raise ValueError("Current protocol differs from Notebook 01.")
    rows=obj["rows"]
    if len({r["patient_id"] for r in rows})!=len(rows):
        raise ValueError("Repeated patient identifier.")
    if set(r["split"] for r in rows)!={"train","val","test"}:
        raise ValueError("Incomplete partitions.")
    exact={}
    for row in rows:
        group=row["exact_sha256"]
        if group in exact and exact[group]!=row["split"]:
            raise ValueError("Exact cine group crosses partitions.")
        exact[group]=row["split"]
    if any(not (cache/"prepared"/r["file"]).is_file() for r in rows):
        raise FileNotFoundError("Restore runtime cache or run Notebook 01.")
    return rows

def select_split(rows,split):
    return [r for r in rows if r["split"]==split]

def load_clip(cache,row):
    with np.load(cache/"prepared"/row["file"],allow_pickle=False) as f:
        x=f["frames"]
    if x.shape!=(FRAMES,SIZE,SIZE) or not np.isfinite(x).all():
        raise ValueError("Invalid prepared clip.")
    return x

def transform_clip(x,condition):
    if condition=="clean":
        return x
    if condition=="reverse":
        return x[::-1].copy()
    if condition=="shuffle":
        return x[np.random.default_rng(SEED).permutation(len(x))]
    if condition=="sparse_4":
        # Four observed points, reconstruct to the same input length.
        keep=np.rint(np.linspace(0,len(x)-1,4)).astype(int)
        pos=np.interp(np.arange(len(x)),keep,np.arange(len(keep)))
        lo,hi=np.floor(pos).astype(int),np.ceil(pos).astype(int)
        w=(pos-lo).astype(np.float32)[:,None,None]
        return (1-w)*x[keep[lo]]+w*x[keep[hi]]
    raise ValueError(condition)

class CineDataset(Dataset):
    def __init__(self,cache,rows,condition="clean"):
        self.cache,self.rows,self.condition=cache,rows,condition
    def __len__(self):
        return len(self.rows)
    def __getitem__(self,index):
        row=self.rows[index]
        x=transform_clip(load_clip(self.cache,row),self.condition)
        return torch.from_numpy(np.ascontiguousarray(x[:,None])),torch.tensor(
            row["ef"]/100,dtype=torch.float32),row["patient_id"]

def loader(cache,rows,shuffle=False,condition="clean",batch=BATCH,seed=SEED):
    return DataLoader(CineDataset(cache,rows,condition),batch_size=batch,
                      shuffle=shuffle,num_workers=0,
                      generator=torch.Generator().manual_seed(seed))

