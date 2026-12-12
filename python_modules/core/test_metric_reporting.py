"""Carry development metric names into independent held-out reports."""
from collections.abc import Mapping
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd


def history_metric_names(history):
    """Read the actual paired Training/Validation channels, in logging order."""
    columns = pd.DataFrame(history).columns
    return tuple(
        column.removeprefix("train_")
        for column in columns
        if column.startswith("train_") and "val_" + column.removeprefix("train_") in columns
    )


def write_metric_profile(path, names, *, identity, settings=None):
    """Persist the ordered development metrics beside a fitted artifact."""
    path = Path(path)
    profile = dict(schema=1, metrics=list(dict.fromkeys(names)),
                   identity=identity, settings=settings or {})
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(profile, allow_nan=False, indent=2), encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def read_metric_profile(path, *, identity, legacy_metrics=()):
    """Restore a fit-bound profile or explicitly label legacy defaults."""
    from warnings import warn

    path = Path(path)
    if not path.is_file():
        warn(f"{path.name}: using legacy metric defaults because the fitted artifact has no metric profile.",
             stacklevel=2)
        return {"metrics": list(legacy_metrics), "settings": {}}
    data = json.loads(path.read_text(encoding="utf-8"))
    names = data.get("metrics")
    if (data.get("schema") != 1 or data.get("identity") != identity
            or not isinstance(names, list) or not all(isinstance(name, str) and name for name in names)
            or len(names) != len(set(names)) or not isinstance(data.get("settings"), dict)):
        raise ValueError(f"Development metric profile does not match its fitted artifact: {path}")
    return data


def test_metric_rows(names, values, *, model, condition="clean", unavailable=None):
    """Report comparable metrics and account for undefined or unavailable measurements.

    A mapping represents already aggregated scores. A table represents one row
    per independent evaluation unit, with the same reduction as development.
    """
    unavailable = unavailable or {}
    rows = []
    for name in dict.fromkeys(names):
        if name not in values or name in unavailable:
            score, count, status = np.nan, 0, "not_comparable"
            reason = unavailable.get(name, "No matching measurement in this Test protocol.")
        else:
            sample = np.atleast_1d(np.asarray(values[name], dtype=float))
            valid = sample[~np.isnan(sample)]
            score = float(valid.mean()) if len(valid) else np.nan
            count = None if isinstance(values, Mapping) else len(valid)
            status = "reported" if len(valid) else "undefined"
            reason = "" if len(valid) else "No finite score under the declared metric definition."
        rows.append(dict(model=model, condition=condition, metric=name, value=score,
                         valid_units=count, status=status, note=reason))
    return rows


def write_test_metric_report(path, rows):
    """Write the development-aligned Test report and return it for display."""
    table = pd.DataFrame(rows, columns=[
        "model", "condition", "metric", "value", "valid_units", "status", "note",
    ])
    table.to_csv(Path(path), index=False)
    return table
