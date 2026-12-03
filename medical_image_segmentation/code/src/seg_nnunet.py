# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Optional official nnU-Net v2 workflow; no training or downloads on import."""

from pathlib import Path
import json
import os
import shutil
import subprocess

from seg_data import cases, cache_root

# =================== 01. Export the declared working grid ====================
def export_nnunet(root,manifest,protocol):
    """Export development cases and a fixed Train/Validation fold.

    Never export held-out Test labels to the nnU-Net development directories.
    The input data are already windowed/resampled; official planning adds its
    own transforms. This is a configured pipeline comparison, not equal compute.
    """
    import nibabel as nib
    base=cache_root(root,protocol["profile"])/"nnunet"
    raw=base/"raw"; pre=base/"preprocessed"; results=base/"results"
    dataset=raw/"Dataset903_MIP03"
    for path in (dataset/"imagesTr",dataset/"labelsTr",dataset/"imagesTs",pre,results):
        path.mkdir(parents=True,exist_ok=True)
    split={"train":[],"val":[]}
    for role in ("train","validation"):
        for case,x,y,a in cases(root,manifest,protocol,role):
            nib.save(nib.Nifti1Image(x.T,a),dataset/"imagesTr"/f"{case}_0000.nii.gz")
            nib.save(nib.Nifti1Image(y.T,a),dataset/"labelsTr"/f"{case}.nii.gz")
            split["train" if role=="train" else "val"].append(case)
    (dataset/"dataset.json").write_text(json.dumps({
        "channel_names":{"0":"windowed_intensity"},"labels":{"background":0,"foreground":1},
        "numTraining":len(split["train"])+len(split["val"]),"file_ending":".nii.gz"
    },indent=2))
    env=dict(os.environ,nnUNet_raw=str(raw),nnUNet_preprocessed=str(pre),nnUNet_results=str(results))
    return env,split

# ============= 02. Optional full official planning and training ==============
def run_nnunet(root,manifest,protocol):
    """Run only on explicit request in a compatible installed environment."""
    for command in ("nnUNetv2_plan_and_preprocess","nnUNetv2_train"):
        if shutil.which(command) is None:
            raise RuntimeError("Install nnU-Net v2 in a compatible dedicated environment first.")
    env,split=export_nnunet(root,manifest,protocol)
    subprocess.run(["nnUNetv2_plan_and_preprocess","-d","903","--verify_dataset_integrity"],
                   env=env,check=True)
    path=Path(env["nnUNet_preprocessed"])/"Dataset903_MIP03"/"splits_final.json"
    path.write_text(json.dumps([split],indent=2))
    subprocess.run(["nnUNetv2_train","903","3d_fullres","0"],env=env,check=True)
    return env
