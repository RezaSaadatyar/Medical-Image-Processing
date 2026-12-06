# ==================== Presented by: Reza Saadatyar (2026) ======================
"""Time-aligned auxiliary point supervision with masked control experiments."""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import f1_score

from timebase import timebase_qc
from video_sequence import procedure_metrics, masked_ce

# ======================= 01. Clock and Spatial Alignment =====================
def align_points(video_t,aux_t,points,offset_s=0.,scale=1.,tolerance_s=.05,
                 causal=False):
    """Map auxiliary clock to video seconds; nearest or past-only matching."""
    v,a,p=np.asarray(video_t,float),np.asarray(aux_t,float),np.asarray(points,float)
    timebase_qc(v)
    timebase_qc(a)
    if p.shape!=(len(a),2) or not np.isfinite([offset_s,scale,tolerance_s]).all() or scale<=0 or tolerance_s<0:
        raise ValueError("Invalid point dimensions or clock calibration.")
    mapped=offset_s+scale*a
    right=np.searchsorted(mapped,v,side="right")
    lo=np.clip(right-1,0,len(a)-1)
    hi=np.clip(right,0,len(a)-1)
    if causal:
        idx=lo
    else:
        idx=np.where(abs(v-mapped[lo])<=abs(v-mapped[hi]),lo,hi)
    error=mapped[idx]-v
    valid=(abs(error)<=tolerance_s)&np.isfinite(p[idx]).all(1)
    if causal:
        valid &= error<=0
    out=p[idx].copy()
    out[~valid]=np.nan
    error=np.where(valid,error,np.nan)
    return out,valid,error

def synthetic_alignment(data,seed=67):
    """Generate an independent synthetic auxiliary clock, not recorded gaze."""
    rng=np.random.default_rng(seed)
    shape=data["xy"].shape
    xy=np.full(shape,np.nan,np.float32)
    valid=np.zeros(shape[:2],bool)
    error=np.full(shape[:2],np.nan)
    for i,mask in enumerate(data["valid"]):
        t=data["time_s"][i,mask]
        keep=rng.random(len(t))>.15
        keep[:2]=True
        offset,scale=.08,1.0005
        # Generate observations slightly before each retained video time.
        source_video_time=t[keep]-.012
        aux_t=(source_video_time-offset)/scale
        points=data["xy"][i,mask][keep]+rng.normal(0,.5,(keep.sum(),2))
        aligned,m,e=align_points(t,aux_t,points,offset,scale,.05,causal=True)
        xy[i,mask],valid[i,mask],error[i,mask]=aligned,m,e
    return xy,valid,error

def auxiliary_control(points,valid,mode,rng):
    """Training-only controls with exactly the same auxiliary-valid mask.

    Shuffled: non-zero cyclic displacement of valid points (exact multiset).
    Random: independent samples from that clip's empirical point marginal.
    """
    p=np.asarray(points,float).copy()
    v=np.asarray(valid,bool)
    ix=np.flatnonzero(v)
    if mode=="vision":
        p[:]=np.nan
    elif mode=="true":
        pass
    elif mode=="shuffled":
        if len(ix)>1:
            p[ix]=np.roll(p[ix],int(rng.integers(1,len(ix))),axis=0)
    elif mode=="random":
        if len(ix):
            p[ix]=p[rng.choice(ix,size=len(ix),replace=True)]
    else:
        raise ValueError(mode)
    return p

def gaussian_heatmaps(points,valid,height,width,sigma=1.5):
    """Peak-normalised heatmaps, x/y points in the output image pixel grid."""
    if sigma<=0 or height<2 or width<2:
        raise ValueError("Invalid heatmap geometry.")
    if points.shape[-1]!=2 or valid.shape!=points.shape[:-1]:
        raise ValueError("Point/mask shape mismatch.")
    y,x=torch.meshgrid(torch.arange(height,device=points.device),
                       torch.arange(width,device=points.device),indexing="ij")
    safe=torch.where(valid[...,None],points,torch.zeros_like(points))
    heat=torch.exp(-((x-safe[...,0,None,None])**2+(y-safe[...,1,None,None])**2)/(2*sigma*sigma))
    return heat*valid[...,None,None]

def pck(reference,prediction,valid,image_shape,alpha=.05):
    """PCK with tolerance alpha times image diagonal (pixels)."""
    r,p,v=np.asarray(reference,float),np.asarray(prediction,float),np.asarray(valid,bool)
    if r.shape!=p.shape or r.shape[-1]!=2 or v.shape!=r.shape[:-1] or alpha<=0:
        raise ValueError("Invalid PCK references or tolerance.")
    keep=v&np.isfinite(r).all(-1)
    if not keep.any():
        return np.nan
    distance=np.linalg.norm(p[keep]-r[keep],axis=-1)
    return float((np.isfinite(distance)&(distance<=alpha*np.linalg.norm(image_shape))).mean())

# ======================= 02. Shared Visual and Temporal Model ================
class GazePhaseModel(nn.Module):
    """Causal video model; auxiliary heatmaps are outputs, not inputs."""
    def __init__(self,n_classes=3,n_tools=1):
        super().__init__()
        self.encoder=nn.Sequential(nn.Conv2d(1,16,3,2,1),nn.GroupNorm(4,16),nn.ReLU(),
                                   nn.Conv2d(16,32,3,2,1),nn.GroupNorm(4,32),nn.ReLU())
        self.recurrent=nn.GRU(32,48,batch_first=True)
        self.phase=nn.Linear(48,n_classes)
        self.tool=nn.Linear(48,n_tools)
        self.heatmap=nn.Conv2d(32,1,1)

    def forward(self,x,valid):
        if x.ndim!=5 or x.shape[:2]!=valid.shape or not valid[:,0].all() or (valid[:,1:]&~valid[:,:-1]).any():
            raise ValueError("Expected right-padded video tensor and valid mask.")
        b,t,c,h,w=x.shape
        maps=self.encoder(x.reshape(b*t,c,h,w))
        tokens=maps.mean((-1,-2)).reshape(b,t,32)*valid[...,None]
        features=self.recurrent(tokens)[0]
        heat=F.interpolate(self.heatmap(maps),size=(h,w),mode="bilinear",align_corners=False)
        return self.phase(features),self.tool(features),heat.reshape(b,t,h,w),features

def joint_loss(outputs,phase,tool,valid,points,aux_valid,mode):
    phase_logits,tool_logits,heat,_=outputs
    phase_loss=masked_ce(phase_logits,phase,valid)
    keep=valid[...,None]&torch.isfinite(tool)
    if not keep.any():
        raise ValueError("No observed tool-presence labels.")
    tool_loss=F.binary_cross_entropy_with_logits(tool_logits[keep],tool[keep])
    aux_keep=aux_valid&valid&torch.isfinite(points).all(-1)
    if mode!="vision" and aux_keep.any():
        target=gaussian_heatmaps(points,aux_keep,heat.shape[-2],heat.shape[-1],sigma=2.)
        # Balanced spatial squared error: background must not dominate sparse peaks.
        weight=1+15*target[aux_keep]
        aux_loss=((heat[aux_keep].sigmoid()-target[aux_keep])**2*weight).sum()/weight.sum()
    else:
        aux_loss=phase_loss.new_zeros(())
    return phase_loss+.5*tool_loss+aux_loss

# ======================== 03. Synthetic and Private Clip Data =================
class AuxiliaryDataset(Dataset):
    def __init__(self,records,partition,mode="vision",seed=67):
        self.records=[r for r in records if r["split"]==partition]
        self.mode=mode if partition=="train" else "true"
        self.seed=seed
        if not self.records:
            raise ValueError(f"Empty {partition} partition.")

    def __len__(self):
        return len(self.records)

    def __getitem__(self,index):
        row=self.records[index]
        if "path" in row:
            with np.load(row["path"],allow_pickle=False) as z:
                data={k:z[k] for k in z.files}
        else:
            data=row["data"]
        p=auxiliary_control(data["aux_xy"],data["aux_valid"],self.mode,
                            np.random.default_rng(self.seed+index))
        return (torch.from_numpy(data["images"]).float(),
                torch.from_numpy(data["valid"]),
                torch.from_numpy(data["phase"]).long(),
                torch.from_numpy(data["tool"]).float(),
                torch.from_numpy(p).float(),
                torch.from_numpy(data["aux_valid"]),index)

def synthetic_records(data):
    xy,valid,error=synthetic_alignment(data)
    records=[]
    for i,pid in enumerate(data["procedure_id"]):
        records.append({"procedure_id":str(pid),"split":str(data["split"][i]),
                        "data":{"images":data["images"][i],"valid":data["valid"][i],
                            "phase":data["phase"][i],"tool":data["tool"][i,:,None],
                            "time_s":data["time_s"][i],"sequence_index":np.arange(data["valid"].shape[1]),
                            "aux_xy":xy[i],"aux_valid":valid[i],"landmarks":data["xy"][i]}})
    return records,error

def aux_loader(records,split,mode,batch_size=4,seed=67):
    dataset=AuxiliaryDataset(records,split,mode,seed)
    return DataLoader(dataset,batch_size=batch_size,shuffle=split=="train",
                      generator=torch.Generator().manual_seed(seed))

def _get_data(row):
    if "path" not in row:
        return row["data"]
    with np.load(row["path"],allow_pickle=False) as z:
        return {k:z[k] for k in z.files}

@torch.inference_mode()
def predict_aux(model,records,split,device,mode="vision",export_features=False):
    model.eval()
    loader=aux_loader(records,split,mode)
    predictions=[]
    tools=[]
    point_rows=[]
    features=[]
    for x,valid,y,tool,_,_,indices in loader:
        x,valid=x.to(device),valid.to(device)
        if x.is_cuda:
            torch.cuda.synchronize(device)
        started=perf_counter()
        phase_logits,tool_logits,heat,z=model(x,valid)
        if x.is_cuda:
            torch.cuda.synchronize(device)
        elapsed=perf_counter()-started
        probabilities=phase_logits.softmax(-1).cpu().numpy()
        tool_prob=tool_logits.sigmoid().cpu().numpy()
        h,w=x.shape[-2:]
        peak=heat.flatten(-2).argmax(-1).cpu().numpy()
        point=np.stack((peak%w,peak//w),axis=-1)
        z=z.cpu().numpy()
        for b,i in enumerate(indices.tolist()):
            row=loader.dataset.records[i]
            data=_get_data(row)
            for j in np.flatnonzero(data["valid"]):
                frame=int(data["sequence_index"][j])
                time=float(data["time_s"][j])
                if data["phase"][j]<0:
                    continue
                common={"procedure_id":row["procedure_id"],"frame":frame,"time_s":time}
                pred=int(probabilities[b,j].argmax())
                predictions.append({**common,"reference":int(data["phase"][j]),
                    "prediction":pred,"confidence":float(probabilities[b,j].max()),
                    "compute_batch_s":elapsed,"batch_valid_frames":int(valid.sum()),
                    "observation_delay_s":0.})
                for k,ref in enumerate(data["tool"][j]):
                    if np.isfinite(ref):
                        tools.append({**common,"tool_index":k,"reference":int(ref),
                                      "probability":float(tool_prob[b,j,k]),
                                      "prediction":int(tool_prob[b,j,k]>=.5)})
                if mode!="vision" and np.isfinite(data["landmarks"][j]).all():
                    ok=pck(data["landmarks"][j:j+1],point[b,j:j+1],np.ones(1,bool),(h,w))
                    point_rows.append({**common,"pck_at_05_diagonal":ok})
                if export_features:
                    features.append({**common,"valid":True,"phase_prediction":pred,
                        "confidence":float(probabilities[b,j].max()),
                        **{f"feature_{k:02d}":float(value) for k,value in enumerate(z[b,j])}})
    return tuple(pd.DataFrame(part) for part in (predictions,tools,point_rows,features))

def fit_aux(records,mode,device,checkpoint,n_classes=3,n_tools=1,epochs=4,seed=67):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model=GazePhaseModel(n_classes,n_tools).to(device)
    optim=torch.optim.AdamW(model.parameters(),lr=1e-3)
    best=-np.inf
    history=[]
    checkpoint=Path(checkpoint)
    checkpoint.parent.mkdir(parents=True,exist_ok=True)
    for epoch in range(1,epochs+1):
        model.train()
        losses=[]
        for x,v,y,tool,p,av,_ in aux_loader(records,"train",mode,seed=seed+epoch):
            x,v,y,tool,p,av=(a.to(device) for a in (x,v,y,tool,p,av))
            optim.zero_grad(set_to_none=True)
            loss=joint_loss(model(x,v),y,tool,v,p,av,mode)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite auxiliary experiment loss.")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            optim.step()
            losses.append(float(loss.detach()))
        val,_,_,_=predict_aux(model,records,"val",device,mode)
        score=float(procedure_metrics(val,n_classes).macro_f1.mean())
        history.append({"epoch":epoch,"mode":mode,"train_batch_mean_loss":np.mean(losses),
                        "validation_procedure_macro_f1":score})
        if score>best:
            best=score
            tmp=checkpoint.with_suffix(".tmp")
            torch.save({"state_dict":model.state_dict(),"mode":mode,"n_classes":n_classes,
                        "n_tools":n_tools,"epoch":epoch},tmp)
            tmp.replace(checkpoint)
    obj=torch.load(checkpoint,map_location="cpu",weights_only=True)
    model.load_state_dict(obj["state_dict"])
    return model.eval(),pd.DataFrame(history)

def tool_metrics(table):
    rows=[]
    for (pid,k),g in table.groupby(["procedure_id","tool_index"]):
        rows.append({"procedure_id":pid,"tool_index":k,"positive_support":int(g.reference.sum()),
                     "f1":f1_score(g.reference,g.prediction,zero_division=0)})
    return pd.DataFrame(rows)

@torch.inference_mode()
def future_invariance(model,x,v,cut):
    model.eval()
    a=model(x,v)[0][:,:cut]
    y=x.clone()
    y[:,cut:]=torch.rand_like(y[:,cut:])
    b=model(y,v)[0][:,:cut]
    return float((a-b).abs().max())
