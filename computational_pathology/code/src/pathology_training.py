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

from pathology_config import EPOCHS,SEED,BAG_MODELS,protocol,seed_everything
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
def fit_linear(name,cache,train,features):
    key={"od_logistic":"od","resnet18_raw":"raw","resnet18_stain":"stain"}[name]
    model=make_pipeline(StandardScaler(),LogisticRegression(
        max_iter=500,class_weight="balanced",random_state=SEED))
    model.fit(features[key],train.tumor)
    joblib.dump({"protocol":protocol(),"model":model},cache/"checkpoints"/f"{name}.joblib")

def score_linear(name,cache,table,features):
    key={"od_logistic":"od","resnet18_raw":"raw","resnet18_stain":"stain"}[name]
    state=joblib.load(cache/"checkpoints"/f"{name}.joblib")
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

def fit_neural(name,cache,training,validation,y_train,y_val,device,bag=False):
    seed_everything()
    model=(BagModel(name) if bag else PatchCNN()).to(device)
    optimiser=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4)
    y_train=np.asarray(y_train)
    if set(y_train)!={0,1}:
        raise ValueError("Both classes required in Training.")
    ratio=(y_train==0).sum()/(y_train==1).sum()
    criterion=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(ratio,dtype=torch.float32,device=device))
    train_loader=loader(training,32,shuffle=True)
    history=[]
    best=-np.inf
    checkpoint=cache/"checkpoints"/f"{name}.pt"
    for epoch in range(1,EPOCHS+1):
        model.train()
        started=perf_counter()
        total,n=0.,0
        for x,y in train_loader:
            optimiser.zero_grad(set_to_none=True)
            loss=criterion(model(model_input(x,device,bag)),y.float().to(device))
            if not torch.isfinite(loss):
                raise ValueError("Non-finite loss.")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimiser.step()
            total+=loss.item()*len(y)
            n+=len(y)
        if str(device).startswith("cuda"):
            torch.cuda.synchronize(device)
        elapsed=perf_counter()-started
        ap=average_precision_score(y_val,predict(model,validation,device,bag))
        history.append({"model":name,"epoch":epoch,"training_loss":total/n,
                        "validation_ap":ap,"training_seconds":elapsed})
        print(name,epoch,"Validation AP:",round(ap,4))
        if ap>best:
            best=ap
            temp=checkpoint.with_suffix(".tmp")
            torch.save({"model":name,"protocol":protocol(),"epoch":epoch,
                        "state_dict":model.state_dict()},temp)
            temp.replace(checkpoint)
    del model,optimiser
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    return pd.DataFrame(history)

def restore(name,cache,device):
    saved=torch.load(cache/"checkpoints"/f"{name}.pt",map_location="cpu",weights_only=True)
    if saved["protocol"]!=protocol() or saved["model"]!=name:
        raise ValueError("Checkpoint protocol mismatch.")
    model=(BagModel(name) if name in BAG_MODELS else PatchCNN())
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
