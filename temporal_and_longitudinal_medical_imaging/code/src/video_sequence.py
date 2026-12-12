# ==================== Presented by: Reza Saadatyar (2026) ======================
"""Masked frame-level video models and independent procedure evaluation."""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import f1_score

from temporal_models import FrameEncoder
from temporal_core import seed_all, fingerprint, select_metrics, optimizer_for, train_task, preview_panels

# =========================== 01. Video Models ===============================
class ConvLSTM(nn.Module):
    """Convolutional gated state [B,hidden,H,W] without future frames."""
    def __init__(self, hidden=16):
        super().__init__()
        self.hidden=hidden
        self.input=nn.Sequential(nn.Conv2d(1,hidden,3,2,1),nn.ReLU(),
                                 nn.Conv2d(hidden,hidden,3,2,1),nn.ReLU())
        self.gates=nn.Conv2d(2*hidden,4*hidden,3,padding=1)

    def forward(self,x,valid):
        b,t,c,h,w=x.shape
        z=self.input(x.reshape(b*t,c,h,w)).reshape(b,t,self.hidden,(h+3)//4,(w+3)//4)
        state=torch.zeros_like(z[:,0])
        memory=torch.zeros_like(state)
        outputs=[]
        for j in range(t):
            i,f,o,g=self.gates(torch.cat((z[:,j],state),1)).chunk(4,1)
            new_memory=f.sigmoid()*memory+i.sigmoid()*g.tanh()
            new_state=o.sigmoid()*new_memory.tanh()
            mask=valid[:,j,None,None,None]
            memory=torch.where(mask,new_memory,memory)
            state=torch.where(mask,new_state,state)
            outputs.append(state.mean((-1,-2)))
        return torch.stack(outputs,1)

class TemporalConv(nn.Module):
    def __init__(self,width=64,causal=True,dilations=(1,2,4)):
        super().__init__()
        self.dilations=tuple(dilations)
        self.layers=nn.ModuleList([nn.Conv1d(width,width,3,dilation=d) for d in self.dilations])
        self.causal=causal

    def forward(self,x,valid):
        h=x.transpose(1,2)
        for d,layer in zip(self.dilations,self.layers):
            pad=(2*d,0) if self.causal else (d,d)
            h=F.relu(layer(F.pad(h,pad)))
            h=h*valid[:,None,:]
        return h.transpose(1,2)

class VideoPhaseModel(nn.Module):
    """Return logits and per-frame features; no frame aggregation in frame-only mode."""
    def __init__(self,kind,n_classes=3,causal=True,channels=(16,32,64),normalization="group",dropout=0.,recurrent_layers=1,attention_heads=4,attention_layers=2,attention_dropout=0.,convlstm_hidden=16,dilations=(1,2,4)):
        super().__init__()
        self.kind,self.causal=kind,causal
        if (causal or kind=="frame") and normalization=="batch":raise ValueError("Batch normalization across frames can leak future observations in training.")
        self.encoder=FrameEncoder(channels,normalization,dropout) if kind!="convlstm" else None
        width=self.encoder.width if self.encoder is not None else convlstm_hidden
        if kind in ("rnn","gru","lstm"):
            klass={"rnn":nn.RNN,"gru":nn.GRU,"lstm":nn.LSTM}[kind]
            self.temporal=klass(width,width,batch_first=True,bidirectional=not causal,num_layers=recurrent_layers,dropout=dropout if recurrent_layers>1 else 0.)
            width*=1 if causal else 2
        elif kind=="convlstm":
            if not causal:
                raise ValueError("This ConvLSTM implementation is forward-only.")
            self.temporal=ConvLSTM(convlstm_hidden)
            width=convlstm_hidden
        elif kind=="tcn":
            self.temporal=TemporalConv(width=width,causal=causal,dilations=dilations)
        elif kind=="attention":
            layer=nn.TransformerEncoderLayer(width,attention_heads,2*width,dropout=attention_dropout,batch_first=True,norm_first=True)
            self.temporal=nn.TransformerEncoder(layer,attention_layers)
            self.time_projection=nn.Linear(2,width)
        elif kind!="frame":
            raise ValueError(kind)
        self.feature_width=width
        self.head=nn.Linear(width,n_classes)

    def forward(self,x,valid,times):
        if x.ndim!=5 or x.shape[:2]!=valid.shape or times.shape!=valid.shape:
            raise ValueError("Expected [B,T,C,H,W], [B,T] mask and times.")
        if not valid[:,0].all() or (valid[:,1:] & ~valid[:,:-1]).any():
            raise ValueError("Expected right padding only, no empty sequence.")
        b,t,c,h,w=x.shape
        if self.kind=="convlstm":
            z=self.temporal(x,valid)
        else:
            z=self.encoder(x.reshape(b*t,c,h,w)).reshape(b,t,self.encoder.width)
            z=z*valid.unsqueeze(-1)
            if self.kind in ("rnn","gru","lstm"):
                packed=nn.utils.rnn.pack_padded_sequence(z,valid.sum(1).cpu(),batch_first=True,
                                                         enforce_sorted=False)
                packed_out=self.temporal(packed)[0]
                z=nn.utils.rnn.pad_packed_sequence(packed_out,batch_first=True,total_length=t)[0]
            elif self.kind=="tcn":
                z=self.temporal(z,valid)
            elif self.kind=="attention":
                seconds=torch.where(valid,times,torch.zeros_like(times))
                elapsed=(seconds-seconds[:,:1]).masked_fill(~valid,0)
                delta=torch.cat([torch.zeros_like(elapsed[:,:1]),elapsed[:,1:]-elapsed[:,:-1]],1)
                delta=delta.masked_fill(~valid,0)
                z=z+self.time_projection(torch.stack([elapsed,delta],-1))
                mask=torch.ones((t,t),dtype=torch.bool,device=x.device).triu(1) if self.causal else None
                z=self.temporal(z,mask=mask,src_key_padding_mask=~valid)
        return self.head(z),z

# ========================= 02. Data and Masked Loss ==========================
class SequenceDataset(Dataset):
    def __init__(self,data,partition):
        self.data=data
        self.indices=np.flatnonzero(data["split"]==partition)
        if not len(self.indices):
            raise ValueError(f"Empty {partition} partition.")
    def __len__(self):
        return len(self.indices)
    def __getitem__(self,j):
        i=self.indices[j]
        d=self.data
        return (torch.from_numpy(d["images"][i]).float(),
                torch.from_numpy(d["valid"][i]),
                torch.from_numpy(np.nan_to_num(d["time_s"][i])).float(),
                torch.from_numpy(d["phase"][i]).long(),int(i))

def batches(data,split,batch_size=4,seed=63):
    return DataLoader(SequenceDataset(data,split),batch_size=batch_size,
                      shuffle=split=="train",generator=torch.Generator().manual_seed(seed))

def masked_ce(logits,target,valid,weight=None,label_smoothing=0.):
    keep=valid & (target!=-100)
    if not keep.any():
        raise ValueError("No labelled valid frames.")
    return F.cross_entropy(logits[keep],target[keep],weight=weight,label_smoothing=label_smoothing)

def class_weights(data,n_classes,device):
    y=data["phase"][data["split"]=="train"]
    counts=np.bincount(y[y>=0],minlength=n_classes)
    if len(counts)!=n_classes or not counts.all():
        raise ValueError("A class is absent from Training; revise the protocol.")
    return torch.tensor(counts.sum()/(n_classes*counts),dtype=torch.float32,device=device)

# =========================== 03. Temporal Metrics ============================
def segments(labels):
    y=np.asarray(labels)
    if y.ndim!=1 or not len(y):
        return []
    starts=np.r_[0,np.flatnonzero(y[1:]!=y[:-1])+1]
    ends=np.r_[starts[1:],len(y)]
    return [(int(y[s]),int(s),int(e)) for s,e in zip(starts,ends)]

def segment_f1(reference,prediction,threshold=.5):
    """Greedy one-to-one same-class segment IoU on frame intervals."""
    ref,pred=segments(reference),segments(prediction)
    if not 0<threshold<=1:
        raise ValueError("IoU threshold must be in (0,1].")
    matches=set()
    tp=0
    for label,start,end in pred:
        scores=[max(0,min(end,b)-max(start,a))/max(1,max(end,b)-min(start,a))
                if c==label and j not in matches else -1
                for j,(c,a,b) in enumerate(ref)]
        if scores and max(scores)>=threshold:
            matches.add(int(np.argmax(scores)))
            tp+=1
    den=len(ref)+len(pred)
    return 2*tp/den if den else np.nan

def transition_metrics(reference,prediction,times,tolerance_s=.5):
    """Match directed transitions once by nearest absolute time, within tolerance."""
    y,p,t=map(np.asarray,(reference,prediction,times))
    if y.shape!=p.shape or p.shape!=t.shape or not np.isfinite(t).all() or (np.diff(t)<=0).any():
        raise ValueError("Expected aligned strictly ordered reference times.")
    r=np.flatnonzero(y[1:]!=y[:-1])+1
    q=np.flatnonzero(p[1:]!=p[:-1])+1
    used=set()
    delays=[]
    for i in r:
        options=[j for j in q if j not in used and
                 (p[j-1],p[j])==(y[i-1],y[i]) and abs(t[j]-t[i])<=tolerance_s]
        if options:
            j=min(options,key=lambda k:abs(t[k]-t[i]))
            used.add(j)
            delays.append(t[j]-t[i])
    return {"matched":len(delays),"missed":len(r)-len(delays),"false":len(q)-len(delays),
            "signed_delay_s":float(np.mean(delays)) if delays else np.nan,
            "absolute_delay_s":float(np.mean(np.abs(delays))) if delays else np.nan}

@torch.inference_mode()
def predict_frames(model,data,partition,device):
    model.eval()
    records=[]
    for x,valid,t,y,indices in batches(data,partition):
        x,valid,t=x.to(device),valid.to(device),t.to(device)
        if x.is_cuda:
            torch.cuda.synchronize(device)
        start=perf_counter()
        logits,_=model(x,valid,t)
        if x.is_cuda:
            torch.cuda.synchronize(device)
        elapsed=perf_counter()-start
        prob=logits.softmax(-1).cpu().numpy()
        for b,i in enumerate(indices.tolist()):
            keep=data["valid"][i]
            times=data["time_s"][i,keep]
            labels=data["phase"][i,keep]
            for j,clock in enumerate(times):
                if labels[j]<0:
                    continue
                records.append({"procedure_id":str(data["procedure_id"][i]),"frame":j,
                                "time_s":clock,"reference":int(labels[j]),
                                "prediction":int(prob[b,j].argmax()),
                                "confidence":float(prob[b,j].max()),
                                "compute_batch_s":elapsed,
                                "batch_valid_frames":int(valid.sum().item()),
                                "observation_delay_s":0. if model.causal or model.kind=="frame" else float(times[-1]-clock)})
    return pd.DataFrame(records)


def preview_test_phase(data, predictions, *, name, path, figsize=(5, 4)):
    """Display the held-out frame associated with an existing prediction row."""
    from temporal_core import preview_panels

    row = predictions.sort_values(["procedure_id", "frame"]).iloc[0]
    indices = np.flatnonzero((data["split"] == "test") & (data["procedure_id"] == row.procedure_id))
    frame = int(row.frame)
    if len(indices) != 1 or not data["valid"][indices[0], frame]:
        raise ValueError("Test frame identity does not match the prediction.")
    index = indices[0]
    if data["phase"][index, frame] != row.reference:
        raise ValueError("Test frame reference does not match the prediction.")
    preview_panels([data["images"][index, frame, 0]], ["Held-out input frame"],
                   f"{name} | Test | reference {row.reference} | prediction {row.prediction}",
                   path, figsize=figsize)


def edit_score(reference,prediction):
    """Normalised Levenshtein similarity between collapsed segment labels."""
    a=[v[0] for v in segments(reference)]
    b=[v[0] for v in segments(prediction)]
    if not a and not b:
        return np.nan
    d=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        row=[i]
        for j,y in enumerate(b,1):
            row.append(min(row[-1]+1,d[j]+1,d[j-1]+int(x!=y)))
        d=row
    return 1-d[-1]/max(len(a),len(b))

def procedure_metrics(table,n_classes=3):
    rows=[]
    for pid,g in table.groupby("procedure_id"):
        g=g.sort_values("frame")
        y,p,t=g.reference.to_numpy(),g.prediction.to_numpy(),g.time_s.to_numpy()
        if not np.all(np.diff(g.frame)==1):
            raise ValueError("Segment evaluation requires contiguous labelled frames.")
        row={"procedure_id":pid,"accuracy":float((y==p).mean()),
             "macro_f1":f1_score(y,p,labels=list(range(n_classes)),average="macro",zero_division=0),
             "segment_f1_at_50":segment_f1(y,p),"edit_score":edit_score(y,p),
             **transition_metrics(y,p,t)}
        for k in range(n_classes):
            row[f"class_{k}_support"]=int((y==k).sum())
            row[f"class_{k}_f1"]=float(f1_score(y==k,p==k,zero_division=0))
        rows.append(row)
    return pd.DataFrame(rows)

# ======================== 04. Train and Select Models ========================
def fit_phase(data,kind,causal,device,checkpoint,epochs=4,n_classes=3,seed=63,*,options=None,output_dir=None):
    from temporal_core import require_development_groups

    require_development_groups(zip(data["procedure_id"], data["split"], strict=True), "Procedure")
    cfg=dict(options or {});seed=cfg.get("seed",seed);seed_all(seed)
    names=select_metrics(cfg,("accuracy","macro_f1","segment_f1_at_50","edit_score"),"macro_f1")
    model=VideoPhaseModel(kind,n_classes,causal,**cfg.get("model_kwargs",{})).to(device)
    opt=optimizer_for(model,cfg,1e-3,1e-4)
    weights=class_weights(data,n_classes,device) if cfg.get("class_weighted",True) else None
    def objective(x,v,t,y):return masked_ce(model(x,v,t)[0],y,v,weights,cfg.get("label_smoothing",0.))
    def count(y,v):
        labels=y[v&(y>=0)]
        return float(weights[labels].sum()) if weights is not None else len(labels)
    def train_epoch(update,epoch,rng):
        total=seen=0
        for x,v,t,y,_ in batches(data,"train",cfg.get("batch",4),seed=seed+epoch):
            x,v,t,y=(a.to(device) for a in (x,v,t,y))
            n=count(y,v);total+=update(lambda:objective(x,v,t,y))*n;seen+=n
        return total/seen
    def evaluate(split):
        total=seen=0
        for x,v,t,y,_ in batches(data,split,cfg.get("batch",4),seed=seed):
            x,v,t,y=(a.to(device) for a in (x,v,t,y));n=count(y,v)
            total+=float(objective(x,v,t,y))*n;seen+=n
        scores=procedure_metrics(predict_frames(model,data,split,device),n_classes)
        return total/seen,{n:float(scores[n].mean()) for n in names}
    from core.training_config import preview_examples, preview_path
    preview_selection, figure_dir = preview_examples(int(np.count_nonzero(data["split"] == "val")), cfg, output_dir)
    def preview(m, epoch):
        for index in preview_selection:
            figure_path = preview_path(figure_dir, Path(checkpoint).stem, epoch, index=index if len(preview_selection)>1 else None)
            i=int(np.flatnonzero(data["split"]=="val")[index]);j=int(np.flatnonzero(data["valid"][i])[0])
            x=torch.from_numpy(data["images"][i:i+1]).float().to(device)
            v=torch.from_numpy(data["valid"][i:i+1]).to(device)
            t=torch.from_numpy(np.nan_to_num(data["time_s"][i:i+1])).float().to(device)
            m.eval()
            with torch.no_grad():p=int(m(x,v,t)[0][0,j].argmax())
            preview_panels([x[0,j,0].cpu()],["Validation frame"],f"{kind} | epoch {epoch} | reference {data['phase'][i,j]}, prediction {p}",
                figure_path, figsize=cfg.get("preview_figsize"))
    # Only development arrays enter the checkpoint identity.
    keep=data["split"]!="test"
    identity={k:fingerprint(v[keep]) for k,v in data.items() if isinstance(v,np.ndarray) and v.ndim and len(v)==len(keep)}
    hist=train_task(model,opt,device,checkpoint,cfg,epochs=epochs,seed=seed,identity=dict(data=identity,kind=kind,causal=causal,classes=n_classes),
        names=names,monitor="macro_f1",mode="max",train_epoch=train_epoch,evaluate=evaluate,preview=preview,
        best_metadata=dict(kind=kind,causal=causal,n_classes=n_classes,model_kwargs=cfg.get("model_kwargs",{})))
    return hist.assign(train_weighted_loss=hist.train_loss,validation_macro_f1=hist.val_macro_f1)

def restore_phase(checkpoint,device):
    obj=torch.load(checkpoint,map_location="cpu",weights_only=True)
    model=VideoPhaseModel(obj["kind"],obj["n_classes"],obj["causal"],**obj.get("model_kwargs",{}))
    model.load_state_dict(obj["state_dict"])
    return model.to(device).eval()

@torch.inference_mode()
def check_causality(model,x,valid,times,cut):
    model.eval()
    original=model(x,valid,times)[0][:,:cut]
    altered=x.clone()
    altered[:,cut:]=torch.rand_like(altered[:,cut:])
    new_times=times.clone()
    new_times[:,cut:]+=11.
    changed=model(altered,valid,new_times)[0][:,:cut]
    return float((original-changed).abs().max())



def inspect_phase_architecture(kind, causal, data, device, *, model_kwargs=None, cut=8):
    """Check architecture dimensions and future-frame dependence on Training clips."""
    ids = np.flatnonzero(data["split"] == "train")[:2]
    if not len(ids):
        raise ValueError("Architecture checks require Training clips.")
    images = torch.from_numpy(data["images"][ids]).to(device)
    valid = torch.from_numpy(data["valid"][ids]).to(device)
    times = torch.from_numpy(np.nan_to_num(data["time_s"][ids])).float().to(device)
    model = VideoPhaseModel(kind, causal=causal, **(model_kwargs or {})).to(device).eval()
    with torch.inference_mode():
        logits, features = model(images, valid, times)
    difference = check_causality(model, images, valid, times, cut)
    if causal and difference > 1e-5:
        raise RuntimeError(f"Future-frame dependence in {kind}: {difference}")
    return {
        "model": kind, "causal": causal, "parameters": sum(p.numel() for p in model.parameters()),
        "logits_shape": str(tuple(logits.shape)), "features_shape": str(tuple(features.shape)),
        "future_perturbation_max": difference,
    }
