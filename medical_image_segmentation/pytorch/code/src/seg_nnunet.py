# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Optional official nnU-Net v2 workflow; no training or downloads on import."""

import sys
from pathlib import Path
import json
import os
import shutil
import subprocess
from importlib.metadata import version

from core.checkpoint import array_identity, experiment_signature

from seg_data import cases, cache_root, checkpoint_directory, spacing_zyx, native_mask_metrics

def _results_dir(root, protocol):
    profile = protocol["profile"]
    if "google.colab" in sys.modules:
        return cache_root(root, profile) / "nnunet" / "results"
    return checkpoint_directory(root, profile) / "nnunet" / "results"


# =================== 01. Export the declared working grid ====================
def export_nnunet(root,manifest,protocol):
    """Export development cases and a fixed Train/Validation fold.

    Never export held-out Test labels to the nnU-Net development directories.
    The input data are already windowed/resampled; official planning adds its
    own transforms. This is a configured pipeline comparison, not equal compute.
    """
    import nibabel as nib
    base=cache_root(root,protocol["profile"])/"nnunet"
    raw=base/"raw"; pre=base/"preprocessed"; results=_results_dir(root, protocol)
    dataset=raw/"Dataset903_MIP03"
    for path in (dataset/"imagesTr",dataset/"labelsTr",dataset/"imagesTs",pre,results):
        path.mkdir(parents=True,exist_ok=True)
    split={"train":[],"val":[]}
    expected=set(manifest.loc[manifest.split.isin(["train","validation"]),"case_id"])
    for folder,suffix in ((dataset/"imagesTr","_0000.nii.gz"),(dataset/"labelsTr",".nii.gz")):
        unexpected={p.name.removesuffix(suffix) for p in folder.glob("*.nii.gz")}-expected
        if unexpected:
            raise ValueError("Existing nnU-Net development cache has incompatible cases.")
    for role in ("train","validation"):
        for case,x,y,a in cases(root,manifest,protocol,role):
            for array,path in ((x,dataset/"imagesTr"/f"{case}_0000.nii.gz"),
                               (y,dataset/"labelsTr"/f"{case}.nii.gz")):
                obj=nib.Nifti1Image(array.T,a)
                obj.header.set_xyzt_units("mm")
                nib.save(obj,path)
            split["train" if role=="train" else "val"].append(case)
    (dataset/"dataset.json").write_text(json.dumps({
        "channel_names":{"0":"windowed_intensity"},"labels":{"background":0,"foreground":1},
        "numTraining":len(split["train"])+len(split["val"]),"file_ending":".nii.gz"
    },indent=2))
    env=dict(os.environ,nnUNet_raw=str(raw),nnUNet_preprocessed=str(pre),nnUNet_results=str(results))
    return env,split

# ============= 02. Optional full official planning and training ==============
def _native_identity(root, manifest, protocol, split, plans_dir):
    return experiment_signature({
        "version": version("nnunetv2"),
        "protocol": protocol,
        "split": split,
        "plans": json.loads((plans_dir / "nnUNetPlans.json").read_text()),
        "dataset": [
            (role, case, array_identity(x), array_identity(y), array_identity(affine))
            for role in ("train", "validation")
            for case, x, y, affine in cases(root, manifest, protocol, role)
        ],
    })


def run_nnunet(root, manifest, protocol, *, resume_training=False):
    """Train the declared fold or explicitly continue its native checkpoint."""
    if shutil.which("nnUNetv2_train") is None:
        raise RuntimeError("Install nnU-Net v2 in a compatible dedicated environment first.")
    base = cache_root(root, protocol["profile"]) / "nnunet"
    dataset = "Dataset903_MIP03"
    plans_dir = base / "preprocessed" / dataset
    fold = _results_dir(root, protocol) / dataset / "nnUNetTrainer__nnUNetPlans__3d_fullres" / "fold_0"
    identity_path = base / "development_identity.json"
    args = ["nnUNetv2_train", "903", "3d_fullres", "0"]
    saved_checkpoints = {item.stem for item in fold.glob("checkpoint_*")
                         if item.suffix in (".pth", ".safetensors")}
    if resume_training:
        if "checkpoint_final" in saved_checkpoints:
            raise ValueError("This nnU-Net fold has already completed.")
        if not saved_checkpoints.intersection({"checkpoint_latest", "checkpoint_best"}):
            raise FileNotFoundError("No interrupted nnU-Net checkpoint for fold 0.")
        if not identity_path.is_file():
            raise ValueError("Existing nnU-Net checkpoint has no recorded development identity.")
        split = {key: manifest.loc[manifest.split == role, "case_id"].tolist()
                 for key, role in (("train", "train"), ("val", "validation"))}
        if json.loads((plans_dir / "splits_final.json").read_text()) != [split]:
            raise ValueError("The saved nnU-Net fold differs from the current development split.")
        identity = _native_identity(root, manifest, protocol, split, plans_dir)
        if json.loads(identity_path.read_text())["signature"] != identity:
            raise ValueError("nnU-Net version, plans, or development data changed.")
        env = dict(os.environ, nnUNet_raw=str(base / "raw"),
                   nnUNet_preprocessed=str(base / "preprocessed"), nnUNet_results=str(_results_dir(root, protocol)))
        args.append("--c")
    else:
        if saved_checkpoints:
            raise FileExistsError("The fold already has checkpoints. Resume an unfinished fold or use a fresh cache.")
        if shutil.which("nnUNetv2_plan_and_preprocess") is None:
            raise RuntimeError("Install the nnU-Net planning and preprocessing command.")
        env, split = export_nnunet(root, manifest, protocol)
        subprocess.run(["nnUNetv2_plan_and_preprocess", "-d", "903", "--verify_dataset_integrity"],
                       env=env, check=True)
        (plans_dir / "splits_final.json").write_text(json.dumps([split], indent=2))
        identity = _native_identity(root, manifest, protocol, split, plans_dir)
        temporary = identity_path.with_suffix(".tmp")
        temporary.write_text(json.dumps({"signature": identity}))
        temporary.replace(identity_path)
    subprocess.run(args, env=env, check=True)
    return env


# ================ 03. Frozen predictions and case evaluation =================
def evaluate_nnunet(root,manifest,protocol,output_dir):
    """Predict reserved cases from the trained fold, without exporting Test labels."""
    import numpy as np
    import pandas as pd
    import nibabel as nib
    from seg_metrics import binary_metrics
    from importlib.metadata import version
    if shutil.which("nnUNetv2_predict") is None:
        raise RuntimeError("Install the compatible nnU-Net v2 environment first.")
    base = cache_root(root, protocol["profile"]) / "nnunet"
    pre = base / "preprocessed" / "Dataset903_MIP03"
    identity_path = base / "development_identity.json"
    if identity_path.is_file():
        expected_split = {key: manifest.loc[manifest.split == role, "case_id"].tolist()
                          for key, role in (("train", "train"), ("val", "validation"))}
        signature = _native_identity(root, manifest, protocol, expected_split, pre)
        if json.loads(identity_path.read_text())["signature"] != signature:
            raise ValueError("The frozen nnU-Net checkpoint belongs to another development identity.")
    env,split=export_nnunet(root,manifest,protocol)
    saved=json.loads((pre/"splits_final.json").read_text())
    if len(saved)!=1 or any(set(saved[0][key])!=set(split[key]) for key in ("train","val")):
        raise ValueError("nnU-Net fold differs from the current development split.")
    # nnU-Net checkpoint convention depends on installed v2 release.
    results=Path(env["nnUNet_results"])/"Dataset903_MIP03"
    folds=list(results.glob("nnUNetTrainer__nnUNetPlans__3d_fullres/fold_0"))
    if len(folds)!=1:raise FileNotFoundError("Train the declared 3d_fullres fold 0 in NB04 first.")
    choices=[name for name in ("checkpoint_best.pth","checkpoint_best.safetensors") if (folds[0]/name).is_file()]
    if len(choices)!=1:raise FileNotFoundError("Expected exactly one best-validation checkpoint for fold 0.")
    folder=Path(env["nnUNet_raw"])/"Dataset903_MIP03"/"imagesTs"
    pred=cache_root(root,protocol["profile"])/"nnunet"/"heldout_predictions"
    pred.mkdir(parents=True,exist_ok=True)
    test_ids=set(manifest.loc[manifest.split=="test","case_id"])
    if {p.name.removesuffix("_0000.nii.gz") for p in folder.glob("*.nii.gz")}-test_ids:
        raise ValueError("Incompatible existing nnU-Net inference inputs.")
    if {p.name.removesuffix(".nii.gz") for p in pred.glob("*.nii.gz")}-test_ids:
        raise ValueError("Incompatible existing nnU-Net prediction cache.")
    for case,x,_,a in cases(root,manifest,protocol,"test"):
        img=nib.Nifti1Image(x.T,a)
        img.header.set_xyzt_units("mm")
        nib.save(img,folder/f"{case}_0000.nii.gz")
    subprocess.run(["nnUNetv2_predict","-i",str(folder),"-o",str(pred),"-d","903",
                    "-c","3d_fullres","-f","0","-chk",choices[0]],env=env,check=True)
    rows=[]
    for case,_,y,a in cases(root,manifest,protocol,"test"):
        obj=nib.load(pred/f"{case}.nii.gz")
        if obj.shape!=y.shape[::-1] or not np.allclose(obj.affine,a,atol=1e-4,rtol=0):
            raise ValueError(f"nnU-Net output grid differs for {case}.")
        mask=np.asarray(obj.dataobj).T
        if not np.isin(mask,[0,1]).all():raise ValueError("Expected binary nnU-Net labels.")
        rows.append({"case_id":case,"model":"official_nnunet_v2_3d_fullres",
                     "source":protocol["source"],"condition":"clean",
                     **binary_metrics(y,mask,spacing_zyx(a)),
                     **native_mask_metrics(root,protocol,case,mask,a)})
    table=pd.DataFrame(rows)
    table.to_csv(output_dir/"07_nnunet_test_metrics.csv",index=False)
    from seg_csv import write_metadata
    write_metadata(output_dir / "07_nnunet_configuration.csv",
        {"version":version("nnunetv2"),"dataset":903,"configuration":"3d_fullres",
         "fold":0,"checkpoint":choices[0],"source":protocol["source"],"split":split})
    return table

