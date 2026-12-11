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
