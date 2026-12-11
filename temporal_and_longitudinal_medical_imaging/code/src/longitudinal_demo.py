# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Independent synthetic multi-visit forecast; not real clinical imaging."""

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
def compare_forecasts(visits,seed=17,*,alpha=1.,resume=False,checkpoint=None,include_train=False):
    table=forecast_table(visits)
    rng=np.random.default_rng(seed)
    indices=rng.permutation(len(table))
    a,b=int(.7*len(table)),int(.85*len(table))
    train,val,test=(table.iloc[idx].copy() for idx in
                    (indices[:a],indices[a:b],indices[b:]))
    cols=["last","baseline","slope_per_day","horizon_days"]
    # No model selection on Test; fixed regularisation on Train.
    def fit():
        from uuid import uuid4
        model=make_pipeline(StandardScaler(),Ridge(alpha=alpha))
        model.fit(train[cols],train.target);model.fit_id=uuid4().hex
        if checkpoint is not None:
            import joblib
            path=Path(checkpoint);path.parent.mkdir(parents=True,exist_ok=True)
            tmp=path.with_suffix(".tmp");joblib.dump(model,tmp);tmp.replace(path)
        return model
    from pathlib import Path
    if checkpoint is not None:
        import joblib
        from core.checkpoint import experiment_signature
        from core.classical_resume import fit_or_restore_estimator
        signature=experiment_signature(dict(train=train.to_dict("records"),alpha=alpha,seed=seed))
        model=fit_or_restore_estimator(checkpoint=checkpoint,signature=signature,fit=fit,restore=joblib.load,resume=resume)
    else:
        if resume:raise ValueError("Resume requires checkpoint.")
        model=fit()
    results=[]
    for split,part in ([("train",train)] if include_train else [])+[("val",val),("test",test)]:
        for name,pred in (("persistence",part["last"].to_numpy()),
                          ("linear_trend",part["last"]+part.slope_per_day*part.horizon_days),
                          ("time_aware_ridge",model.predict(part[cols]))):
            for subject,y,p in zip(part.subject,part.target,pred):
                results.append({"subject":subject,"split":split,"model":name,
                                "reference":y,"prediction":p})
    return pd.DataFrame(results)

