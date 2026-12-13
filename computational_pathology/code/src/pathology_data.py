# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Select disjoint controlled slide-derived bags, then extract only their patches."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import PurePosixPath
import shutil
import tarfile

import numpy as np
import pandas as pd
from PIL import Image

from pathology_config import (SOURCE_REPO,SOURCE_FILE,SOURCE_REVISION,
                              BAG_SIZE,BAG_PAIRS,SEED,SIZE,protocol)

# ===================== 01. Source and Hospital Partition =====================
def acquire(cache):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo_id=SOURCE_REPO,repo_type="dataset",
                           filename=SOURCE_FILE,revision=SOURCE_REVISION,
                           local_dir=cache/"source")

def read_metadata(archive):
    # Sequential passes avoid unpacking hundreds of thousands of files.
    with tarfile.open(archive,"r|gz") as tar:
        for member in tar:
            if member.isfile() and PurePosixPath(member.name).name=="metadata.csv":
                # pandas expects a seekable CSV input. Buffer only metadata.
                with tar.extractfile(member) as source:
                    csv_bytes = BytesIO(source.read())
                return pd.read_csv(csv_bytes, dtype={"patient": str})
    raise FileNotFoundError("Official metadata.csv not found.")

def validate_metadata(table):
    columns=["patient","node","slide","center","x_coord","y_coord","tumor"]
    if not set(columns)<=set(table.columns) or table[columns].isna().any().any():
        raise ValueError("Missing required source metadata.")
    x=table[columns].copy()
    if not x.patient.str.fullmatch(r"\d{3}").all():
        raise ValueError("Expected zero-padded source patient IDs.")
    for key in columns[1:]:
        v=pd.to_numeric(x[key],errors="raise")
        if not np.isfinite(v).all() or not (v==v.astype(int)).all():
            raise ValueError("Non-integer source field: "+key)
        x[key]=v.astype(int)
    if not x.tumor.isin([0,1]).all() or not x.center.isin(range(5)).all():
        raise ValueError("Unexpected class or hospital.")
    if x.duplicated(["patient","node","x_coord","y_coord"]).any():
        raise ValueError("Repeated patch coordinates.")
    if (x.groupby("patient").center.nunique()>1).any() or (
        x.groupby("slide")[["patient","node","center"]].nunique()>1).to_numpy().any() or (
        x.groupby(["patient","node"]).slide.nunique()>1).any():
        raise ValueError("Inconsistent slide or patient linkage.")
    x["split"]=x.center.map({0:"train",3:"train",4:"train",1:"val",2:"test"})
    x["source_file"]=[f"patches/patient_{p}_node_{n}/patch_patient_{p}_node_{n}_x_{a}_y_{b}.png"
                      for p,n,a,b in x[["patient","node","x_coord","y_coord"]].itertuples(index=False,name=None)]
    return x

# ====================== 02. Controlled Bag Construction ======================
def construct_bags(table,pairs=BAG_PAIRS,size=BAG_SIZE,seed=SEED):
    """Known-label construction only; never sample with a label at inference."""
    if size<4 or pairs<1:
        raise ValueError("Invalid bag design.")
    rng=np.random.default_rng(seed)
    records=[]
    for slide,g in table.groupby("slide",sort=True):
        g=g.sort_values(["x_coord","y_coord"]).reset_index(drop=True)
        neg=list(rng.permutation(np.flatnonzero(g.tumor.to_numpy()==0)))
        pos=list(rng.permutation(np.flatnonzero(g.tumor.to_numpy()==1)))
        for k in range(pairs):
            positive_count=1+k%min(3,size-1)
            if len(pos)<positive_count or len(neg)<2*size-positive_count:
                break
            for label,count in ((0,0),(1,positive_count)):
                idx=[pos.pop() for _ in range(count)]+[neg.pop() for _ in range(size-count)]
                rng.shuffle(idx)
                bag=f"bag_{rng.bytes(8).hex()}"
                for j,i in enumerate(idx):
                    row=g.iloc[int(i)].to_dict()
                    row.update(bag_id=bag,bag_label=label,instance=j,
                               patch_id=f"{bag}_tile{j:02d}.png")
                    records.append(row)
    result=pd.DataFrame(records)
    if result.empty:
        raise ValueError("No eligible mixed-label slides.")
    audit_bags(result,size)
    return result

def audit_bags(table,size=BAG_SIZE):
    if table.source_file.duplicated().any() or table.patch_id.duplicated().any():
        raise ValueError("A patch was reused.")
    for key,g in table.groupby("bag_id"):
        if len(g)!=size or g.slide.nunique()!=1 or g.patient.nunique()!=1 or (
            g.split.nunique()!=1 or g.bag_label.nunique()!=1 or
            int(g.tumor.max())!=int(g.bag_label.iloc[0])):
            raise ValueError("Invalid bag: "+key)
    if (table.groupby("patient").split.nunique()>1).any():
        raise ValueError("Patient overlap.")
    for split,g in table.groupby("split"):
        if set(g.bag_label)!={0,1} or set(g.tumor)!={0,1}:
            raise ValueError("Both labels required in each partition.")
    if set(table.split)!={"train","val","test"}:
        raise ValueError("Incomplete partitions.")

# ============= 03. Extract Selected Files and Audit Exact Copies =============
def prepare_source(cache):
    archive=acquire(cache)
    source=validate_metadata(read_metadata(archive))
    table=construct_bags(source)
    targets=dict(zip(table.source_file,table.patch_id))
    found=set()
    with tarfile.open(archive,"r|gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            parts=PurePosixPath(member.name).parts
            if "patches" not in parts:
                continue
            key="/".join(parts[parts.index("patches"):])
            if key not in targets:
                continue
            if key in found:
                raise ValueError("Duplicate archive patch: "+key)
            dest=cache/"patches"/targets[key]
            temp=dest.with_suffix(".part")
            with tar.extractfile(member) as src,temp.open("wb") as out:
                shutil.copyfileobj(src,out)
            temp.replace(dest)
            found.add(key)
            if len(found)==len(targets):
                break
    if found!=set(targets):
        raise FileNotFoundError("Selected source files missing from archive.")
    groups={}
    hashes=[]
    for row in table.itertuples(index=False):
        image=read_patch(cache,row.patch_id)
        digest=sha256(image.tobytes()).hexdigest()
        if digest in groups and groups[digest]!=row.split:
            raise ValueError("Exact decoded patch crosses hospital partitions.")
        groups[digest]=row.split
        hashes.append(digest)
    table["exact_sha256"]=hashes
    tmp=cache/"01_manifest.tmp"
    table.to_csv(tmp,index=False)
    tmp.replace(cache/"01_manifest.csv")
    (cache/"01_protocol.json").write_text(json.dumps(protocol(),indent=2))
    return table

def read_patch(cache,patch_id):
    with Image.open(cache/"patches"/patch_id) as image:
        rgb=np.asarray(image.convert("RGB"))
    if rgb.shape!=(SIZE,SIZE,3):
        raise ValueError("Unexpected native patch shape.")
    return rgb

def load_manifest(cache):
    if not (cache/"01_manifest.csv").is_file():
        raise FileNotFoundError("Run Notebook 01 or restore private cache.")
    if json.loads((cache/"01_protocol.json").read_text())!=protocol():
        raise ValueError("Manifest protocol mismatch.")
    table=pd.read_csv(cache/"01_manifest.csv",dtype={"patient":str})
    audit_bags(table)
    if (table.groupby("exact_sha256").split.nunique()>1).any():
        raise ValueError("Exact duplicate across splits.")
    if not all((cache/"patches"/f).is_file() for f in table.patch_id):
        raise FileNotFoundError("Prepared patches missing.")
    return table

def split_table(table,split):
    return table[table.split.eq(split)].reset_index(drop=True)
