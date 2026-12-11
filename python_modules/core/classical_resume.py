"""Safe completed-estimator reuse; no fake epoch resume for batch estimators."""
from pathlib import Path
from uuid import uuid4
import joblib


def fit_or_restore_estimator(*, checkpoint, signature, fit, restore, resume=False):
    """Resume at candidate boundaries via trusted local checkpoint + identity sidecar.

    The estimator's own fit algorithm remains unchanged. An interrupted candidate
    that has never completed is fitted again; a mismatched sidecar fails loudly.
    """
    checkpoint = Path(checkpoint)
    sidecar = checkpoint.with_suffix(checkpoint.suffix + ".resume.joblib")
    if resume and sidecar.is_file():
        saved = joblib.load(sidecar)
        if saved["signature"] != signature:
            raise ValueError(f"Classical resume configuration changed: {checkpoint}")
        model = restore(checkpoint)
        if getattr(model, "fit_id", None) != saved["fit_id"]:
            raise ValueError(f"Classical checkpoint/sidecar identity mismatch: {checkpoint}")
        print(f"Restored completed estimator: {checkpoint.name}")
        return model
    model = fit()
    if not getattr(model, "fit_id", None):
        raise ValueError("Fitted estimator lacks a run identity.")
    temp = sidecar.with_name(f".{sidecar.name}.{uuid4().hex}.tmp")
    try:
        joblib.dump({"signature": signature, "fit_id": model.fit_id}, temp)
        temp.replace(sidecar)
    finally:
        temp.unlink(missing_ok=True)
    return model


def completed_estimator(checkpoint, signature, fit, *, resume=False,
                        identity_key="signature", value_key="value"):
    """Reuse a trusted completed fit with the exact declared input identity."""
    path = Path(checkpoint)
    if resume and path.is_file():
        saved = joblib.load(path)
        if not isinstance(saved, dict) or saved.get(identity_key) != signature or value_key not in saved:
            raise ValueError(f"Completed estimator identity or format differs: {path}")
        print(f"Restored completed estimator: {path.name}")
        return saved[value_key]
    estimator = fit()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        joblib.dump({identity_key: signature, value_key: estimator}, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return estimator
