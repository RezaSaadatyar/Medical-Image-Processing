# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Independent synthetic multi-visit forecast; not real clinical imaging."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ============= 01. Generate Irregular Synthetic Visit Sequences ==============
def synthetic_visit_image(area_index,seed):
    """Generate a fictional structure; thresholded area is a teaching index."""
    rng=np.random.default_rng(seed)
    y,x=np.indices((96,96))
    centre=rng.uniform(45,51,size=2)
    radius=np.sqrt(30*np.clip(area_index,5,100)/np.pi)
    mask=(x-centre[0])**2+(y-centre[1])**2<=radius**2
    image=np.clip(.15+.65*mask+rng.normal(0,.08,mask.shape),0,1).astype(np.float32)
    return image

def simulate(seed=17,n=300):
    rng=np.random.default_rng(seed)
    records=[]
    for i in range(n):
        days=np.r_[0,np.cumsum(rng.integers(30,181,size=3))]
        initial=rng.uniform(35,75)
        slope=rng.normal(-.006,.018)
        measurement=initial+slope*days+rng.normal(0,2,size=4)
        # Synthetic index only; no clinical validation or disease interpretation.
        for visit,(day,value) in enumerate(zip(days,measurement)):
            image_seed=int(rng.integers(0,2**31-1))
            image=synthetic_visit_image(value,image_seed)
            measured_index=float((image>.5).sum()/30)
            records.append({"subject":f"synthetic_{i:04d}","visit":visit,
                            "day":int(day),"index":measured_index,
                            "generator_index":float(value),"image_seed":image_seed})
    return pd.DataFrame(records)

def forecast_table(visits):
    rows=[]
    for subject,g in visits.groupby("subject"):
        g=g.sort_values("visit")
        if len(g)!=4 or not np.all(np.diff(g.day)>0):
            raise ValueError("Expected four strictly ordered synthetic visits.")
        observed=g.iloc[:3]
        target=g.iloc[3]
        t=observed.day.to_numpy(float)
        y=observed["index"].to_numpy(float)
        slope=np.polyfit(t,y,1)[0]
        # Next appointment date is prespecified; its measurement is not observed.
        rows.append({"subject":subject,"last":y[-1],"baseline":y[0],
                     "slope_per_day":slope,"horizon_days":target.day-t[-1],
                     "target":target["index"]})
    return pd.DataFrame(rows)

# ================= 02. Subject-Level Splits and Forecasting ==================
def split_forecast(visits, seed=17):
    """Prepare one subject-disjoint partition for every forecasting model."""
    table=forecast_table(visits)
    rng=np.random.default_rng(seed)
    indices=rng.permutation(len(table))
    a,b=int(.7*len(table)),int(.85*len(table))
    train,val,test=(table.iloc[idx].copy() for idx in
                    (indices[:a],indices[a:b],indices[b:]))
    return {"train": train, "val": val, "test": test}


FORECAST_FEATURES = ("last", "baseline", "slope_per_day", "horizon_days")


def fit_forecast_ridge(train, *, seed=17, alpha=1., resume=False, checkpoint=None):
    """Fit the time-aware ridge only on Training, or restore a matched completed fit."""
    import joblib
    from uuid import uuid4
    from core.checkpoint import experiment_signature
    from core.classical_resume import fit_or_restore_estimator

    path = Path(checkpoint) if checkpoint is not None else None

    def fit():
        model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        model.fit(train[list(FORECAST_FEATURES)], train.target)
        model.fit_id = uuid4().hex
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".tmp")
            joblib.dump(model, temporary)
            temporary.replace(path)
        return model

    if path is None:
        if resume:
            raise ValueError("Resume requires checkpoint.")
        return fit()
    signature = experiment_signature(dict(train=train.to_dict("records"), alpha=alpha, seed=seed))
    return fit_or_restore_estimator(checkpoint=path, signature=signature, fit=fit,
                                    restore=joblib.load, resume=resume)


def score_forecast(parts, method, *, model=None, include_train=False):
    """Evaluate one fixed forecast on the named shared partitions."""
    records = []
    for split in (("train", "val", "test") if include_train else ("val", "test")):
        part = parts[split]
        if method == "persistence":
            prediction = part["last"].to_numpy()
        elif method == "linear_trend":
            prediction = part["last"] + part.slope_per_day * part.horizon_days
        elif method == "time_aware_ridge" and model is not None:
            prediction = model.predict(part[list(FORECAST_FEATURES)])
        else:
            raise ValueError(f"Unavailable forecast method: {method}")
        records.extend({"subject": subject, "split": split, "model": method,
                        "reference": reference, "prediction": predicted}
                       for subject, reference, predicted in zip(part.subject, part.target, prediction))
    return pd.DataFrame(records)


def compare_forecasts(visits, seed=17, *, alpha=1., resume=False, checkpoint=None, include_train=False):
    """Compatibility entry point for all three independently defined forecasts."""
    parts = split_forecast(visits, seed)
    model = fit_forecast_ridge(parts["train"], seed=seed, alpha=alpha, resume=resume,
                               checkpoint=checkpoint)
    forecasts = [score_forecast(parts, method, model=model, include_train=include_train)
                 for method in ("persistence", "linear_trend", "time_aware_ridge")]
    combined = pd.concat(forecasts, ignore_index=True)
    order = {"train": 0, "val": 1, "test": 2}
    return combined.sort_values("split", key=lambda column: column.map(order), kind="stable").reset_index(drop=True)
