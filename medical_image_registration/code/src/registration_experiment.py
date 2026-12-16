# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Evaluate matched case IDs using a shared field convention."""

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
import json
from uuid import uuid4
from core.checkpoint import experiment_signature
from registration_reporting import file_fingerprint, metric_names, preview_registration, registration_metrics

from registration_config import checkpoint_directory, MODELS, SOURCE_URL
from registration_data import load_case
from registration_geometry import (evaluate_field, geometry_metadata, warp,
                                   jacobian_determinant, inverse_consistency_mm)
from classical_registration import classical_field, homogeneous_from_transform

# ================ 01. Prespecified Moving-Image Perturbations ================
def perturb(case,condition):
    result = dict(case)
    x = case["moving"]
    if condition == "clean":
        return result
    if condition == "contrast_0.8":
        result["moving"] = np.clip(.8*x+.1,0,1).astype(np.float32)
    elif condition == "blur_1":
        result["moving"] = gaussian_filter(x,1).astype(np.float32)
    else:
        raise ValueError(condition)
    return result

# ================ 02. Per-Case Evaluation and Reconciliation =================
def _weights_digest(name, cache):
    return (file_fingerprint(checkpoint_directory(cache) / f"{name}.pt")
            if name in MODELS[5:] else None)


def _field_signature(name, cache, row, condition, settings, weights_digest):
    return experiment_signature({
        "model": name, "row": row, "condition": condition, "config": settings or {},
        "file": file_fingerprint(cache / "prepared" / row["file"]),
        "checkpoint": weights_digest,
    })


def _spatial_path(cache, stage, row, name):
    return cache / "spatial_v9" / f"{stage}_{row['split']}_{row['case_id']}_{name}.npz"


def _candidate_path(output_dir, stage, split, name):
    return output_dir / f"{stage}_{split}_{name}_cases.csv"


def _save_case_table(path, table):
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        table.to_csv(temporary, index=False)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _check_spatial_metadata(archive, path, signature):
    metadata = json.loads(str(archive["metadata_json"]))
    if metadata.get("signature") != signature:
        raise ValueError(f"Incompatible cached registration: {path}. Rerun its producing method cell.")
    return metadata


def load_spatial(cache, stage, row, name, *, settings=None, arrays=("field_zyx",)):
    """Read a clean field only if its input, settings and fitted weights still match."""
    path = _spatial_path(cache, stage, row, name)
    signature = _field_signature(name, cache, row, "clean", settings, _weights_digest(name, cache))
    with np.load(path, allow_pickle=False) as archive:
        metadata = _check_spatial_metadata(archive, path, signature)
        return metadata, {key: archive[key] for key in arrays}


def evaluate_candidate(name,cache,rows,device=None,condition="clean",stage=None,*,settings=None,
                       resume=False,metrics=None,output_dir=None,trace=False,
                       preview_figsize=(14, 7),show_preview=True):
    if name not in MODELS or not rows:
        raise ValueError("Expected an existing registration method and at least one case.")
    split = rows[0]["split"]
    if any(row["split"] != split for row in rows):
        raise ValueError("Evaluate one declared split at a time.")
    names = metric_names(metrics)
    weights_digest = _weights_digest(name, cache)
    trace_requested = trace and name in MODELS[1:5]
    if name in MODELS[5:]:
        from learning_registration import restore_model, score_model, registration_objective
        import torch
        model = restore_model(name,cache,device)
    records=[];traces=[]
    for index,row in enumerate(rows):
        case=perturb(load_case(cache,row),condition)
        transform=None
        values=None
        field = None
        signature = _field_signature(name, cache, row, condition, settings, weights_digest)
        path = _spatial_path(cache, stage, row, name)
        if resume and stage is not None and condition=="clean" and path.exists():
            with np.load(path,allow_pickle=False) as saved:
                metadata = _check_spatial_metadata(saved, path, signature)
                recorded = metadata.get("iteration_trace", [])
                if not trace_requested or metadata.get("trace_recorded") or recorded:
                    field = saved["field_zyx"]
                    elapsed = float(metadata["registration_seconds"])
                    if trace_requested:
                        traces.extend(recorded)
            if field is not None:
                print("Restored completed registration:", row["case_id"], name)
            else:
                print("Recomputing registration to record optimizer iterations:", row["case_id"], name)
        if field is None:
            local_trace=[]
            def on_iteration(value):
                local_trace.append(dict({k:(None if isinstance(v,float) and not np.isfinite(v) else v) for k,v in value.items()},model=name,case_id=row["case_id"],split=row["split"]))
            if name in MODELS[5:]:
                field,elapsed=score_model(model,case,device)
            else:
                field,elapsed,transform=classical_field(name,case,return_transform=True,settings=settings,
                    callback=on_iteration if trace_requested else None)
            traces.extend(local_trace)
            if stage is not None and condition=="clean":
                values=evaluate_field(case,field)
                save_spatial(cache,stage,row,case,name,field,values,transform,
                    signature=signature,elapsed=elapsed,trace=local_trace,trace_recorded=trace_requested)
        if values is None:values=evaluate_field(case,field)
        # Keep the full scientific evidence; configured metrics control reporting.
        selected = {key: values[key] for key in names if key in values}
        missing = [key for key in names if key not in values]
        if missing:
            selected.update(registration_metrics(case, field, missing))
        evaluation_objective = {}
        if stage in ("04", "06") and name in MODELS[5:] and model.objective_settings is not None:
            with torch.inference_mode():
                loss, similarity, smooth, inverse, _ = registration_objective(
                    model, case, device, model.objective_settings,
                )
            evaluation_objective = dict(loss=float(loss), similarity_loss=float(similarity),
                                        smoothness=float(smooth), inverse_mm2=float(inverse))
        records.append({"model":name,"case_id":row["case_id"],"split":row["split"],
                        "condition":condition,"registration_seconds":elapsed,**values,**selected,
                        **evaluation_objective, "field_signature": signature})
        print(f"{name} | case {index+1}/{len(rows)} ({row['case_id']}) | "+
              " | ".join(f"{k}: {v:.5g}" for k,v in selected.items()),flush=True)
        if index==0 and output_dir is not None and stage is not None:
            figure = f"{stage}_{row['split']}_{name}_prediction.png"
            preview_registration(case,field,title=f"{name} | {row['split']} | case {row['case_id']}",
                path=cache/"spatial_v9"/figure,
                figsize=preview_figsize,show=show_preview)
            (output_dir / figure).unlink(missing_ok=True)
    if traces and output_dir is not None and stage is not None:
        pd.DataFrame(traces).to_csv(output_dir/f"{stage}_{name}_iteration_trace.csv",index=False)
    table = pd.DataFrame(records)
    if stage is not None and output_dir is not None and condition == "clean":
        _save_case_table(_candidate_path(output_dir, stage, split, name), table)
    return table.drop(columns="field_signature")


def reconcile(table,rows,models):
    expected = {(m,r["case_id"]) for m in models for r in rows}
    actual = list(zip(table.model,table.case_id))
    if len(actual)!=len(set(actual)) or set(actual)!=expected:
        raise ValueError("Saved rows do not match every requested model/case.")
    if not table.split.eq(rows[0]["split"]).all() or not table.condition.eq("clean").all():
        raise ValueError("Expected clean results from the declared split.")
    if not np.isfinite(table.dice).all():
        raise ValueError("Undefined Dice prevents complete comparison.")
    return table


def collect_candidate_results(results, rows, models):
    """Require every independent model cell before producing comparative evidence."""
    missing = [name for name in models if name not in results]
    if missing:
        raise ValueError("Run these registration cells before comparing: " + ", ".join(missing))
    return reconcile(pd.concat([results[name] for name in models], ignore_index=True), rows, models)


def load_candidate_results(cache, output_dir, stage, rows, models, *, settings=None):
    """Combine completed candidate tables with matching inputs and fitted weights."""
    results = {}
    split = rows[0]["split"]
    for name in models:
        path = _candidate_path(output_dir, stage, split, name)
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path.name}. Run the {name} cell in Notebook {stage}.")
        table = reconcile(pd.read_csv(path, dtype={"field_signature": str}), rows, (name,))
        weights = _weights_digest(name, cache)
        signatures = {row["case_id"]: _field_signature(name, cache, row, "clean", settings, weights)
                      for row in rows}
        if not table["field_signature"].eq(table["case_id"].map(signatures)).all():
            raise ValueError(f"Stale case results in {path.name}. Rerun its method cell.")
        results[name] = table.drop(columns="field_signature")
    return results

def summary(table):
    return table.groupby("model",sort=False).agg(
        cases=("case_id","size"),mean_dice=("dice","mean"),
        median_dice=("dice","median"),mean_asd_mm=("asd_mm","mean"),
        asd_defined_cases=("asd_mm","count"),mean_hd95_mm=("hd95_mm","mean"),
        hd95_defined_cases=("hd95_mm","count"),
        mean_iou=("iou","mean"), mean_ncc=("ncc","mean"),
        mean_relative_volume_change=("relative_volume_change","mean"),mean_nonpositive_jacobian_fraction=(
            "nonpositive_jacobian_fraction","mean"),
        mean_out_of_bounds_fraction=("out_of_bounds_fraction","mean"),
        median_registration_seconds=("registration_seconds","median")
    ).reset_index()


# ========== 03. Local Spatial Artefacts and Reverse-map Evaluation ===========
def save_spatial(cache, stage, row, case, name, field, metrics, transform=None, *,
                 signature=None, elapsed=None, trace=None, trace_recorded=False):
    """Cache original-data arrays outside Git; store numeric QC with provenance."""
    import json
    path = _spatial_path(cache, stage, row, name)
    meta = geometry_metadata(case, row["case_id"], name, SOURCE_URL, row["split"])
    meta.update(signature=signature,registration_seconds=elapsed,iteration_trace=trace or [],
                trace_recorded=trace_recorded)
    meta["qc"] = {k: (None if isinstance(v, float) and not np.isfinite(v) else v)
                  for k,v in metrics.items()}
    extras = {}
    if transform is not None and name in MODELS[:3]:
        matrix = homogeneous_from_transform(transform)
        extras["physical_affine_fixed_to_moving"] = matrix
        meta["physical_affine_fixed_to_moving"] = matrix.tolist()
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as out:
        np.savez_compressed(out, field_zyx=field,
                            warped=warp(case["moving"],field),
                            warped_mask=warp(case["moving_mask"],field,0),
                            jacobian=jacobian_determinant(field),
                            metadata_json=np.array(json.dumps(meta, allow_nan=False)), **extras)
    temporary.replace(path)
    return path


def reverse_case(case):
    out = dict(case)
    for suffix in ("", "_mask"):
        out["fixed"+suffix], out["moving"+suffix] = case["moving"+suffix], case["fixed"+suffix]
    return out


def evaluate_inverse(name, cache, row, forward, device=None, *, settings=None):
    case = load_case(cache,row)
    backward_case = reverse_case(case)
    if name in MODELS[5:]:
        from learning_registration import restore_model, score_model
        model = restore_model(name,cache,device)
        backward,_ = score_model(model,backward_case,device)
    else:
        backward,_ = classical_field(name,backward_case,settings=settings)
    residual, coverage = inverse_consistency_mm(forward,backward,case["spacing_xyz"])
    return {"case_id":row["case_id"], "model":name,
            "inverse_mean_mm":float(residual.mean()) if residual.size else np.nan,
            "inverse_median_mm":float(np.median(residual)) if residual.size else np.nan,
            "inverse_p95_mm":float(np.percentile(residual,95)) if residual.size else np.nan,
            "inverse_valid_fraction":coverage}


def cached_inverse_evidence(name, cache, rows, stage, device=None, *, settings=None):
    """Measure inverse consistency for the requested model's saved forward fields."""
    results = []
    for row in rows:
        _, saved = load_spatial(cache, stage, row, name, settings=settings)
        results.append(evaluate_inverse(name, cache, row, saved["field_zyx"], device, settings=settings))
    return pd.DataFrame(results)

