# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Patch-supervised and independent bag-supervised experiments."""

from time import perf_counter
import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader,TensorDataset
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score

from pathology_config import checkpoint_directory, EPOCHS,SEED,BAG_MODELS,protocol,seed_everything
from pathology_data import read_patch
from pathology_preprocessing import stain_shift
from pathology_models import PatchCNN,BagModel,encoder_input
from pathology_features import load_features,bag_arrays

# ================== 01. Patch Datasets and Common Evidence ===================
class PatchDataset(Dataset):
    def __init__(self,cache,table,condition="clean"):
        self.cache,self.table,self.condition=cache,table.reset_index(drop=True),condition
    def __len__(self):
        return len(self.table)
    def __getitem__(self,i):
        row=self.table.iloc[i]
        rgb=read_patch(self.cache,row.patch_id)
        if self.condition=="shift":
            rgb=stain_shift(rgb)
        return rgb.copy(),np.float32(row.tumor)

def loader(dataset,batch=32,shuffle=False):
    return DataLoader(dataset,batch_size=batch,shuffle=shuffle,num_workers=0,
                      generator=torch.Generator().manual_seed(SEED))

def patch_reference(table):
    return table[["patch_id","patient","tumor"]].rename(columns={"tumor":"label"})

def bag_reference(table):
    return table[["bag_id","patient","bag_label"]].drop_duplicates().sort_values(
        "bag_id").rename(columns={"bag_label":"label"}).reset_index(drop=True)

def records(reference,name,scores):
    result=reference.copy()
    result["model"]=name
    result["score"]=np.asarray(scores,float)
    return result

# ============ 02. Classical and Frozen Transfer Patch Classifiers ============
def fit_linear(name,cache,train,features,*,options=None,resume=False):
    from pathology_fit import completed_fit
    cfg=dict({"max_iter":500,"class_weight":"balanced","random_state":SEED},**(options or {}))
    key={"od_logistic":"od","resnet18_raw":"raw","resnet18_stain":"stain"}[name]
    model=completed_fit(checkpoint_directory(cache)/f"{name}_completed.joblib",cfg,(features[key],train.tumor.to_numpy()),
        lambda:make_pipeline(StandardScaler(),LogisticRegression(**cfg)).fit(features[key],train.tumor),resume=resume)
    joblib.dump({"protocol":protocol(),"model":model},checkpoint_directory(cache)/f"{name}.joblib")

def score_linear(name,cache,table,features):
    key={"od_logistic":"od","resnet18_raw":"raw","resnet18_stain":"stain"}[name]
    state=joblib.load(checkpoint_directory(cache)/f"{name}.joblib")
    if state["protocol"]!=protocol():
        raise ValueError("Checkpoint protocol mismatch.")
    return records(patch_reference(table),name,state["model"].predict_proba(features[key])[:,1])

# ============= 03. Neural Training with Validation AP Selection ==============
def model_input(x,device,bag):
    if bag:
        return x.float().to(device)
    return encoder_input(x.numpy(),device)

@torch.inference_mode()
def predict(model,dataset,device,bag):
    model.eval()
    parts=[]
    for x,_ in loader(dataset,batch=32):
        parts.append(torch.sigmoid(model(model_input(x,device,bag))).cpu().numpy())
    return np.concatenate(parts)

def fit_neural(name,cache,training,validation,y_train,y_val,device,bag=False,*,options=None):
    from pathology_fit import train_binary,history_plot
    from core.checkpoint import atomic_torch_save
    seed_everything();cfg=dict(options or {});model_options=cfg.get("model_kwargs",{})
    model=(BagModel(name,**model_options) if bag else PatchCNN(**model_options)).to(device)
    y_train=np.asarray(y_train)
    if set(y_train)!={0,1}:raise ValueError("Both classes required in Training.")
    cfg.setdefault("pos_weight",float((y_train==0).sum()/(y_train==1).sum()))
    cfg.setdefault("optimizer_kwargs",{"weight_decay":1e-4});cfg.setdefault("gradient_clip",1.)
    batch=cfg.get("batch_size",32)
    tr=loader(training,batch,shuffle=True);va=loader(validation,batch)
    # Hash ordered independent identities; raw patch bytes are checked without exporting images.
    def identity(dataset):
        if isinstance(dataset,TensorDataset):return list(dataset.tensors)
        from hashlib import sha256
        return [dataset.table[["patch_id","patient","tumor"]].to_dict("records"),[
            sha256((dataset.cache/"patches"/str(k)).read_bytes()).hexdigest() for k in dataset.table.patch_id],dataset.condition]
    checkpoint=checkpoint_directory(cache)/f"{name}_latest.pt"
    private=checkpoint_directory(cache)/"private_training";private.mkdir(parents=True,exist_ok=True)
    hist=train_binary(model,tr,va,lambda m,a:m(a[0]),device,epochs=EPOCHS,options=cfg,checkpoint=checkpoint,
        output_dir=None,tag=name,identity=[identity(training),identity(validation),protocol()],
        adapter=lambda x,y:([model_input(x,device,bag)],y))
    selected=hist[-1]["selected_epoch"]
    atomic_torch_save({"model":name,"protocol":protocol(),"epoch":selected,"model_kwargs":model_options,
        "state_dict":{k:v.detach().cpu() for k,v in model.state_dict().items()}},checkpoint_directory(cache)/f"{name}.pt")
    # No patient-image previews or model checkpoints enter the public output ZIP.
    frame=pd.DataFrame([dict(model=name,**r) for r in hist]);frame.to_csv(private/f"{name}_history.csv",index=False)
    return frame

def restore(name,cache,device):
    saved=torch.load(checkpoint_directory(cache)/f"{name}.pt",map_location="cpu",weights_only=True)
    if saved["protocol"]!=protocol() or saved["model"]!=name:
        raise ValueError("Checkpoint protocol mismatch.")
    kwargs=saved.get("model_kwargs",{})
    model=(BagModel(name,**kwargs) if name in BAG_MODELS else PatchCNN(**kwargs))
    model.load_state_dict(saved["state_dict"])
    return model.to(device).eval()

def bag_dataset(table,features):
    x,y,ids,patients=bag_arrays(table,features["raw"])
    return TensorDataset(torch.from_numpy(x),torch.from_numpy(y.astype(np.float32)))

def score_patch(name,cache,table,device,features,condition="clean"):
    if name=="cnn_patch":
        model=restore(name,cache,device)
        values=predict(model,PatchDataset(cache,table,condition),device,False)
        return records(patch_reference(table),name,values)
    return score_linear(name,cache,table,features)

def score_bag(name,cache,table,features,device):
    model=restore(name,cache,device)
    values=predict(model,bag_dataset(table,features),device,True)
    return records(bag_reference(table),name,values)

