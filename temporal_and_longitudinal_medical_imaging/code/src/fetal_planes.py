# ==================== Presented by: Reza Saadatyar (2026) =====================
"""Optional authorised FETAL_PLANES_DB patient-disjoint plane baseline."""
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, balanced_accuracy_score

def run_plane_baseline(root,seed=64,*,options=None,checkpoint_dir=None):
    cfg=dict(options or {})
    root=Path(root)
    table=pd.read_csv(root/"FETAL_PLANES_DB_data.csv",sep=";")
    table.columns=table.columns.str.strip()
    required={"Image_name","Patient_num","Plane","Train"}
    if not required.issubset(table) or table[list(required)].isna().any().any():
        raise ValueError("Check original dataset metadata and source release.")
    table["Image_name"]=table.Image_name.astype(str).str.strip()
    table["Plane"]=table.Plane.astype(str).str.strip()
    table["Train"]=pd.to_numeric(table.Train,errors="raise")
    if not table.Train.isin([0,1]).all() or table.Image_name.duplicated().any():
        raise ValueError("Invalid official split or duplicate image identifiers.")
    if (table.groupby("Patient_num").Train.nunique()>1).any():
        raise ValueError("Official patient overlap; do not silently redefine Test.")
    train=table[table.Train.eq(1)].copy(); test=table[table.Train.eq(0)].copy()
    a,b=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed).split(
        train,groups=train.Patient_num))
    val=train.iloc[b].copy(); train=train.iloc[a].copy()
    classes=sorted(train.Plane.unique())
    if set(val.Plane)!=set(classes) or set(test.Plane)!=set(classes):
        raise ValueError("Split missing a plane class; inspect protocol.")
    def features(rows):
        vectors=[]
        for name in rows.Image_name:
            path=root/"Images"/(name+".png")
            with Image.open(path) as image:
                arr=np.asarray(image.convert("L").resize((32,32)),dtype=np.float32)/255.
            vectors.append(arr.ravel())
        return np.asarray(vectors)
    x,y=features(train),train.Plane.to_numpy()
    xv=features(val); xt=features(test)
    scores=[]; candidates=[]
    for c in cfg.get("C_values",(.01,.1,1.)):
        from temporal_core import fingerprint
        from core.checkpoint import experiment_signature
        from core.classical_resume import fit_or_restore_estimator
        import joblib
        from uuid import uuid4
        def fit():
            model=make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=cfg.get("max_iter",500),
                class_weight=cfg.get("class_weight","balanced"),random_state=seed))
            model.fit(x,y);model.fit_id=uuid4().hex
            if checkpoint_dir is not None:
                tmp=path.with_suffix(".tmp");joblib.dump(model,tmp);tmp.replace(path)
            return model
        if checkpoint_dir is not None:
            path=Path(checkpoint_dir)/f"fetal_C_{c}.joblib";path.parent.mkdir(parents=True,exist_ok=True)
            signature=experiment_signature(dict(x=fingerprint(x),y=fingerprint(y),validation=fingerprint(xv),
                classes=classes,C=c,seed=seed,options={k:v for k,v in cfg.items() if k!="resume_training"}))
            model=fit_or_restore_estimator(checkpoint=path,signature=signature,fit=fit,restore=joblib.load,resume=cfg.get("resume_training",False))
        else:
            if cfg.get("resume_training"):raise ValueError("Resume requires local checkpoint directory.")
            model=fit()
        pred=model.predict(xv)
        score=f1_score(val.Plane,pred,labels=classes,average="macro",zero_division=0)
        candidates.append((score,c,model)); scores.append({"C":c,"train_macro_f1":f1_score(y,model.predict(x),labels=classes,average="macro",zero_division=0),"validation_macro_f1":score})
    _,chosen,model=max(candidates,key=lambda a:a[0])
    pred=model.predict(xt)
    patient_weight=1/test.groupby("Patient_num").Patient_num.transform("size").to_numpy()
    aggregate=pd.DataFrame([{"selected_C":chosen,"patients":test.Patient_num.nunique(),
        "images":len(test),"macro_f1":f1_score(test.Plane,pred,labels=classes,average="macro",
        sample_weight=patient_weight,zero_division=0),
        "balanced_accuracy":balanced_accuracy_score(test.Plane,pred,sample_weight=patient_weight)}])
    private=test[["Image_name","Patient_num","Plane"]].assign(prediction=pred)
    return pd.DataFrame(scores),aggregate,private

