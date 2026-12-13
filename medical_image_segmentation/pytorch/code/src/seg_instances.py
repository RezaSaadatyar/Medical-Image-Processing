# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Independent microscopy instance and simulated label-efficiency experiments."""

from copy import deepcopy
from uuid import uuid4
from hashlib import sha256
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage import feature, filters, morphology, segmentation, draw
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from seg_models import UNet
from seg_losses import loss_value
from seg_metrics import binary_metrics,instance_metrics,match_instances
from seg_training import seed_all, make_optimizer
from core.epoch_session import EpochSession
from core.checkpoint import atomic_torch_save
from seg_reporting import average_metrics, make_mask_preview, metric_names, preview_mask
from seg_data import grouped_case_split

# =========== 01. Independent field images and instance annotations ===========
def synthetic_field(index,size=64,seed=2026):
    """Known non-overlapping discs; a teaching proxy for bright nuclei."""
    rng=np.random.default_rng(seed+index)
    yy,xx=np.ogrid[:size,:size]
    labels=np.zeros((size,size),np.int32)
    for i in range(1,10):
        for _ in range(60):
            radius=int(rng.integers(4,10))
            cy,cx=rng.integers(radius,size-radius,2)
            mask=(yy-cy)**2+(xx-cx)**2<=radius**2
            if not np.any(labels[mask]):
                labels[mask]=i
                break
    image=.12+.12*np.sin(xx/12)+.65*(labels>0)+rng.normal(0,.12,labels.shape)
    return np.clip(image,0,1).astype(np.float32),labels

def _read_bbbc(folder):
    image_files=list((folder/"images").glob("*.png"))
    if len(image_files)!=1:raise ValueError(f"Ambiguous field image: {folder.name}")
    image=np.asarray(Image.open(image_files[0]).convert("L"),dtype=np.float32)/255
    decoded=np.ascontiguousarray(image)
    digest=sha256(str(decoded.shape).encode())
    digest.update(memoryview(decoded).cast("B"))
    exact_group=digest.hexdigest()
    labels=np.zeros(image.shape,np.int32)
    masks=sorted((folder/"masks").glob("*.png"))
    if not masks: raise ValueError(f"Missing instance labels: {folder.name}")
    for i,path in enumerate(masks,1):
        mask=np.asarray(Image.open(path).convert("L"))>0
        if mask.shape!=image.shape or np.any(labels[mask]):
            raise ValueError(f"Misaligned or overlapping annotation: {path.name}")
        labels[mask]=i
    if len(np.unique(labels[labels>0])) != len(masks):
        raise ValueError(f"Empty source instance annotation: {folder.name}")
    if min(image.shape)<8:
        raise ValueError(f"Field too small for three pooling stages: {folder.name}")
    return image,labels,0,exact_group

def instance_cohort(root,profile="bbbc038",limit=None,seed=2026):
    """Separate image-field protocol; BBBC donor/experiment independence unverified."""
    rng=np.random.default_rng(seed)
    items=[]
    if profile=="synthetic":
        for i in range(60):
            x,y=synthetic_field(i,seed=seed)
            items.append((f"field_{i:03d}",x,y,0,f"field_{i:03d}"))
    elif profile=="bbbc038":
        raw=Path(root)/"data"/"raw"/"BBBC038v1"
        raw.mkdir(parents=True,exist_ok=True)
        archive=raw/"stage1_train.zip"
        folder=raw/"stage1_train"
        if not folder.is_dir():
            if not archive.is_file():
                temp=archive.with_suffix(".tmp")
                urlretrieve("https://data.broadinstitute.org/bbbc/BBBC038/stage1_train.zip",temp)
                temp.replace(archive)
            folder.mkdir(exist_ok=True)
            with ZipFile(archive) as z:
                for name in z.namelist():
                    path=(folder/name).resolve()
                    if not path.is_relative_to(folder.resolve()):
                        raise ValueError("Unsafe archive path.")
                z.extractall(folder)
        paths=sorted(p.parent for p in folder.rglob("images") if p.is_dir() and (p.parent/"masks").is_dir())
        if len(paths)<5:raise ValueError("BBBC image/mask fields not found.")
        if limit is not None:
            paths=[paths[i] for i in sorted(rng.choice(len(paths),min(limit,len(paths)),replace=False))]
        for p in paths:
            x,y,lost,group=_read_bbbc(p)
            items.append((p.name,x,y,lost,group))
    else:raise ValueError("Expected synthetic or bbbc038.")
    ids=[i[0] for i in items]
    if len(ids)!=len(set(ids)):raise ValueError("Repeated image-field identifiers.")
    groups={i[0]:i[4] for i in items}
    roles=grouped_case_split(ids,groups,seed)
    table=pd.DataFrame([{"field_id":i[0],"split":roles[i[0]],"source":profile,
                         "exact_group":i[4],"height_px":i[1].shape[0],
                         "width_px":i[1].shape[1],"reference_instances":len(np.unique(i[2][i[2]>0]))} for i in items])
    parts={s:[(i,x,y) for i,x,y,_,_ in items if roles[i]==s]
           for s in ("train","validation","test")}
    return table,parts

# ======== 02. Classical instance separation and star-convex geometry =========
def watershed_instances(image):
    smooth=filters.gaussian(image,1)
    foreground=smooth>filters.threshold_otsu(smooth)
    distance=ndi.distance_transform_edt(foreground)
    peaks=feature.peak_local_max(distance,min_distance=3,labels=foreground)
    markers=np.zeros(image.shape,np.int32)
    for i,p in enumerate(peaks,1):markers[tuple(p)]=i
    return segmentation.watershed(-distance,markers,mask=foreground)

def radial_targets(labels,rays=16,max_radius=64):
    """Ray marching in pixel units; clipped for elongated non-star-convex objects."""
    yy,xx=np.indices(labels.shape)
    radii=np.zeros((rays,*labels.shape),np.float32)
    obj=np.zeros(labels.shape,np.float32)
    for i in np.unique(labels[labels>0]):
        mask=labels==i
        d=ndi.distance_transform_edt(mask)
        obj[mask]=d[mask]/max(d.max(),1)
    for k,theta in enumerate(np.linspace(0,2*np.pi,rays,endpoint=False)):
        live=labels>0
        for step in range(1,max_radius+1):
            r=yy+round(step*np.sin(theta));c=xx+round(step*np.cos(theta))
            valid=(r>=0)&(r<labels.shape[0])&(c>=0)&(c<labels.shape[1])
            live &= valid & (labels[np.clip(r,0,labels.shape[0]-1),np.clip(c,0,labels.shape[1]-1)]==labels)
            radii[k,live]=step
            if not live.any():break
    return obj,radii

class RadialNet(nn.Module):
    """PyTorch educational StarDist-inspired objectness/ray head."""
    def __init__(self, rays=16, *, model_kwargs=None):
        super().__init__()
        if rays < 3:
            raise ValueError("At least three radial rays are required.")
        architecture = {"width": 12, **(model_kwargs or {})}
        self.net = UNet(cout=rays + 1, **architecture)
    def forward(self,x):
        z=self.net(x)
        return z[:,:1],F.softplus(z[:,1:])

def decode_radial(objectness,radii,threshold=.35,nms=.3):
    angles=np.linspace(0,2*np.pi,radii.shape[0],endpoint=False)
    peaks=feature.peak_local_max(objectness,min_distance=3,threshold_abs=threshold,exclude_border=False)
    peaks=sorted(peaks,key=lambda p:objectness[tuple(p)],reverse=True)
    candidates=[];out=np.zeros(objectness.shape,np.int32)
    for cy,cx in peaks:
        dist=np.clip(radii[:,cy,cx],1,64)
        rr,cc=draw.polygon(cy+dist*np.sin(angles),cx+dist*np.cos(angles),shape=out.shape)
        if not len(rr):continue
        y0,y1,x0,x1=int(rr.min()),int(rr.max())+1,int(cc.min()),int(cc.max())+1
        mask=np.zeros((y1-y0,x1-x0),bool);mask[rr-y0,cc-x0]=True
        area=int(mask.sum())
        region=out[y0:y1,x0:x1]
        if not (mask & (region==0)).any():continue
        suppressed=False
        for ay0,ay1,ax0,ax1,old,old_area in candidates:
            iy0,iy1,ix0,ix1=max(y0,ay0),min(y1,ay1),max(x0,ax0),min(x1,ax1)
            if iy0>=iy1 or ix0>=ix1:continue
            overlap=int((mask[iy0-y0:iy1-y0,ix0-x0:ix1-x0] &
                         old[iy0-ay0:iy1-ay0,ix0-ax0:ix1-ax0]).sum())
            if overlap/(area+old_area-overlap)>nms:
                suppressed=True;break
        if suppressed:continue
        candidates.append((y0,y1,x0,x1,mask,area))
        region[mask&(region==0)]=len(candidates)
    return out

def native_logits(model,image,device,radial=False):
    """Native-grid tiled inference; aggregate continuous outputs before decoding."""
    from monai.inferers import sliding_window_inference
    x=torch.as_tensor(image[None,None],dtype=torch.float32)
    def predictor(t):
        z=model(t)
        return torch.cat(z,dim=1) if radial else z
    return sliding_window_inference(x,(256,256),1,predictor,overlap=.5,
                                    mode="gaussian",sw_device=device,
                                    device=torch.device("cpu"))[0]

@torch.no_grad()
def radial_predict(model,image,device,threshold=.35):
    model.eval()
    z=native_logits(model,image,device,radial=True)
    return decode_radial(z[0].sigmoid().numpy(),z[1:].numpy(),threshold)

def radial_crop(image,labels,rng,size=256):
    """Sample a native-pixel crop, optionally centred on a training nucleus."""
    h,w=labels.shape
    points=np.argwhere(labels>0)
    centre=points[rng.integers(len(points))] if len(points) and rng.random()<.5 else np.array([rng.integers(h),rng.integers(w)])
    y0,x0=np.clip(centre-size//2,0,np.maximum(np.array([h,w])-size,0))
    sl=(slice(y0,y0+size),slice(x0,x0+size))
    x,y=image[sl],labels[sl]
    # Artificial crop edges truncate objects; exclude these from ray regression.
    clipped=np.unique(np.concatenate([y[0] if y0>0 else np.array([0]),
                  y[-1] if y0+len(y)<h else np.array([0]),
                  y[:,0] if x0>0 else np.array([0]),
                  y[:,-1] if x0+y.shape[1]<w else np.array([0])]))
    valid=(y>0)&~np.isin(y,clipped[clipped>0])
    return x,y,valid

def _field_session(model,opt,rng,train,val,config,options,tag,monitor,names,preview,extra=None):
    options=dict(options or {})
    folder=options.get("resume_dir")
    path=Path(folder)/f"{tag}.latest.pt" if folder else None
    callbacks=list(options.get("callbacks",()))
    if preview is not None:
        callbacks.append(preview)
    fingerprints=[(i,sha256(np.ascontiguousarray(x).tobytes()).hexdigest(),
                   sha256(np.ascontiguousarray(y).tobytes()).hexdigest()) for i,x,y in [*train,*val]]
    return EpochSession(model,opt,rng,path,{"config":config,"train_ids":[i for i,_,_ in train],
        "val_ids":[i for i,_,_ in val],"fields":fingerprints,"metrics":names,
        "device":str(next(model.parameters()).device),"torch":str(torch.__version__)},
        monitor=monitor,log_keys={"train_loss","val_loss",*["train_"+n for n in names],*["val_"+n for n in names]},
        resume=options.get("resume_training",False),callbacks=callbacks,
        early_stopping=options.get("early_stopping"),reduce_lr=options.get("reduce_lr"),
        save_every=options.get("checkpoint_every",1),keep=options.get("checkpoint_keep",1),extra=extra,
        verbose=options.get("verbose",True), csv_logger=options.get("csv_logger", True), experiment_name=tag, settings=options)

def train_radial(train,val,device,epochs=5,seed=2026,*,options=None,lr=.001,rays=16,model_kwargs=None,ray_weight=.1,
                 model=None, optimizer=None):
    if model is None:
        seed_all(seed)
    rng=np.random.default_rng(seed)
    if not np.isfinite(ray_weight) or ray_weight < 0:
        raise ValueError("ray_weight must be finite and nonnegative.")
    model=RadialNet(rays=rays, model_kwargs=model_kwargs).to(device) if model is None else model.to(device)
    options=dict(options or {})
    opt=make_optimizer(model,{"lr":lr,"optimizer":options.get("optimizer","adamw"),
                              "optimizer_kwargs":options.get("optimizer_kwargs",{})}) if optimizer is None else optimizer
    names=list(dict.fromkeys(["object_f1",*options.get("instance_metrics",("panoptic_quality",))]))
    session=_field_session(model,opt,rng,train,val,{"seed":seed,"rays":rays,"lr":lr,"model":model_kwargs or {}, "ray_weight":ray_weight,
        "optimizer":options.get("optimizer","adamw"),"optimizer_kwargs":options.get("optimizer_kwargs",{})},
        options,"radial","val_object_f1",names,
        make_mask_preview(val, options, "radial", lambda m, x: radial_predict(m, x, device),
                          epochs=epochs, instance=True))
    for epoch in session.epochs(epochs):
        model.train();losses=[]
        for k in rng.permutation(len(train)):
            _,x,y=train[k]
            x,y,valid=radial_crop(x,y,rng)
            obj,rad=radial_targets(y,rays=rays)
            image=torch.tensor(x[None,None],device=device)
            target=torch.tensor(obj[None,None],device=device)
            distance=torch.tensor(rad[None],device=device)
            p,r=model(image)
            foreground=torch.tensor(valid[None,None],device=device)
            ray_error=(r-distance).abs()*foreground
            loss=F.binary_cross_entropy_with_logits(p,target)+ray_weight*ray_error.sum()/foreground.sum().clamp_min(1)/r.shape[1]
            opt.zero_grad();loss.backward();opt.step();losses.append(float(loss.detach()))
        tr=average_metrics([instance_metrics(y,radial_predict(model,x,device)) for _,x,y in train],names)
        va=average_metrics([instance_metrics(y,radial_predict(model,x,device)) for _,x,y in val],names)
        # Native validation objectness BCE, explicitly distinct from the joint
        # sampled ray-regression training objective.
        val_loss=[]
        with torch.no_grad():
            for _,x,y in val:
                z=native_logits(model,x,device,radial=True)[0]
                obj,_=radial_targets(y,rays=rays)
                val_loss.append(float(F.binary_cross_entropy_with_logits(z,torch.from_numpy(obj).float())))
        session.record({"epoch":epoch,"train_loss":float(np.mean(losses)),"val_loss":float(np.mean(val_loss)),
            **{"train_"+k:v for k,v in tr.items()},**{"val_"+k:v for k,v in va.items()},
            "validation_object_f1":va["object_f1"]},epochs)
        if session.stop_training: break
    selected_epoch = session.finish()
    history = pd.DataFrame(session.history)
    history.attrs["selected_epoch"] = selected_epoch
    return model,history

# ============ 03. Sparse labels and simulated annotation budgets =============
def scribble_mask(labels,seed=2026):
    """Simulate foreground skeleton and sparse background labels."""
    y=labels>0
    scribble=morphology.skeletonize(y)
    rng=np.random.default_rng(seed)
    background=np.argwhere(~ndi.binary_dilation(y))
    if len(background):
        chosen=background[rng.choice(len(background),min(100,len(background)),replace=False)]
        scribble[tuple(chosen.T)]=True
    return y.astype(np.float32),scribble

def boxes_from_instances(labels):
    boxes=[]
    for i in np.unique(labels[labels>0]):
        points=np.argwhere(labels==i)
        lo=points.min(0);hi=points.max(0)+1
        boxes.append((int(lo[0]),int(hi[0]),int(lo[1]),int(hi[1])))
    return boxes

def box_loss(logits,boxes,ignore_projection=()):
    p=logits.sigmoid()
    inside=torch.zeros_like(p,dtype=torch.bool)
    positives=[]
    for y0,y1,x0,x1 in ignore_projection:
        inside[:,:,y0:y1,x0:x1]=True
    for y0,y1,x0,x1 in boxes:
        inside[:,:,y0:y1,x0:x1]=True
        crop=p[:,:,y0:y1,x0:x1]
        # At least one foreground element along each box projection.
        positives.append(-torch.log(crop.amax(-1).clamp_min(1e-6)).mean()
                         -torch.log(crop.amax(-2).clamp_min(1e-6)).mean())
    outside=F.binary_cross_entropy_with_logits(logits[~inside],torch.zeros_like(logits[~inside])) if (~inside).any() else logits.sum()*0
    return outside+(torch.stack(positives).mean() if positives else logits.sum()*0)

@torch.no_grad()
def semantic_probability(model,image,device):
    model.eval()
    return native_logits(model,image,device)[0].sigmoid().numpy()

def weak_crop(image,rng,size=256):
    """Image-coordinate crop independent of reference labels."""
    h,w=image.shape
    y=int(rng.integers(max(h-size,0)+1))
    x=int(rng.integers(max(w-size,0)+1))
    return slice(y,min(y+size,h)),slice(x,min(x+size,w))


def crop_boxes(boxes,sl):
    """Clip box support; enforce projections only for complete boxes."""
    sy,sx=sl
    complete=[];partial=[]
    for y0,y1,x0,x1 in boxes:
        a,b=max(y0,sy.start),min(y1,sy.stop)
        c,d=max(x0,sx.start),min(x1,sx.stop)
        if a>=b or c>=d:continue
        box=(a-sy.start,b-sy.start,c-sx.start,d-sx.start)
        (complete if (a,b,c,d)==(y0,y1,x0,x1) else partial).append(box)
    return complete,partial


def fit_weak(train,val,labelled,mode,device,epochs=4,steps=32,seed=2026,*,options=None,tag=None,lr=.001,model_kwargs=None,
             model=None, optimizer=None):
    """Train-only oracle simulator; unlabelled masks never enter optimisation."""
    if model is None:
        seed_all(seed)
    rng=np.random.default_rng(seed)
    options=dict(options or {})
    model=UNet(**dict({"width":12},**(model_kwargs or {}))).to(device) if model is None else model.to(device)
    teacher=deepcopy(model).eval()
    opt=make_optimizer(model,{"lr":lr,"optimizer":options.get("optimizer","adamw"),"optimizer_kwargs":options.get("optimizer_kwargs",{})}) if optimizer is None else optimizer
    labelled=set(labelled)
    observed=[(i,x,y) for i,x,y in train if i in labelled]
    unlabelled=[x for i,x,_ in train if i not in labelled]
    if not observed:raise ValueError("No labelled development fields.")
    annotations=0
    sparse={}
    for i,x,y in observed:
        if mode=="scribble":
            sparse[i]=scribble_mask(y)
            annotations+=int(sparse[i][1].sum())
        elif mode=="box":
            sparse[i]=boxes_from_instances(y)
            annotations+=len(sparse[i])
        else:
            annotations+=y.size
    names=metric_names(options.get("metrics"))
    if set(names)&{"hd95","assd"}: raise ValueError("Weak-field epoch metrics use overlap only.")
    session=_field_session(model,opt,rng,train,val,{"seed":seed,"mode":mode,"labelled":sorted(labelled),
        "steps":steps,"lr":lr,"model":model_kwargs or {},"optimizer":options.get("optimizer","adamw"),
        "optimizer_kwargs":options.get("optimizer_kwargs",{})},options,tag or mode,"val_dice",names,
        make_mask_preview(val, options, tag or mode, lambda m, x: semantic_probability(m, x, device),
                          epochs=epochs, semantic_reference=True),
        extra={"teacher":teacher})
    for epoch in session.epochs(epochs):
        model.train();losses=[]
        pseudo_total=pseudo_foreground=pseudo_background=0
        for _ in range(steps):
            i,x,y=observed[int(rng.integers(len(observed)))]
            sl=weak_crop(x,rng)
            image=torch.tensor(x[sl][None,None],device=device)
            logits=model(image)
            if mode=="scribble":
                foreground,observed_mask=sparse[i]
                valid=observed_mask[sl]
                if valid.any():
                    target=torch.tensor(foreground[sl][None,None],device=device)
                    loss=loss_value(logits,target,"bce",torch.tensor(valid[None,None],device=device))
                else:
                    # No observed labels in this crop; do not apply an AdamW update.
                    continue
            elif mode=="box":
                complete,partial=crop_boxes(sparse[i],sl)
                loss=box_loss(logits,complete,partial)
            else:
                target=torch.tensor((y[sl]>0)[None,None],device=device,dtype=torch.float32)
                loss=loss_value(logits,target)
            if mode=="teacher" and epoch>1 and unlabelled:
                ufield=unlabelled[int(rng.integers(len(unlabelled)))]
                u=torch.tensor(ufield[weak_crop(ufield,rng)][None,None],device=device)
                with torch.no_grad():soft=teacher(u).sigmoid()
                student=model((u+torch.randn_like(u)*.05).clamp(0,1))
                confident=(soft>.9)|(soft<.1)
                pseudo_total+=soft.numel()
                pseudo_foreground+=int((soft>.9).sum())
                pseudo_background+=int((soft<.1).sum())
                pseudo=F.binary_cross_entropy_with_logits(student[confident],(soft[confident]>.5).float()) if confident.any() else student.sum()*0
                loss=loss+.3*pseudo+.2*F.mse_loss(student.sigmoid(),soft)
            opt.zero_grad();loss.backward();opt.step()
            with torch.no_grad():
                for a,b in zip(teacher.parameters(),model.parameters()):
                    a.mul_(.98).add_(b,alpha=.02)
            losses.append(float(loss.detach()))
        if not losses:raise ValueError("No observed training labels in the sampled crops.")
        # Only dense observed training labels are evaluated; weak annotations do
        # not expose hidden dense masks for monitoring or model selection.
        va=average_metrics([binary_metrics(y>0,semantic_probability(model,x,device)>=.5,surface=False)
                            for _,x,y in val],names)
        tr=average_metrics([binary_metrics(y>0,semantic_probability(model,x,device)>=.5,surface=False)
                            for _,x,y in observed],names) if mode in {"dense","teacher"} else {n:float("nan") for n in names}
        # Dense validation objective is comparable across annotation modes.
        with torch.no_grad():
            val_loss=float(np.mean([float(loss_value(native_logits(model,x,device)[None],
                torch.from_numpy((y>0)[None,None]).float())) for _,x,y in val]))
        session.record({"epoch":epoch,"train_loss":float(np.mean(losses)),"val_loss":val_loss,
            **{"train_"+k:v for k,v in tr.items()},**{"val_"+k:v for k,v in va.items()},
            "validation_dice":va["dice"],"optimiser_updates":len(losses),"sampled_crops":steps,
            "pseudo_candidate_pixels":pseudo_total,
            "pseudo_foreground_fraction":pseudo_foreground/pseudo_total if pseudo_total else np.nan,
            "pseudo_background_fraction":pseudo_background/pseudo_total if pseudo_total else np.nan},epochs)
        if session.stop_training: break
    selected_epoch = session.finish()
    history = pd.DataFrame(session.history)
    history.attrs["selected_epoch"] = selected_epoch
    return model,history,annotations

def entropy_selection(model,train,initial,budget,device):
    """Image-level uncertainty acquisition over the unlabelled training pool."""
    scores=[]
    for i,x,_ in train:
        if i in initial:continue
        p=np.clip(semantic_probability(model,x,device),1e-6,1-1e-6)
        score=float((-p*np.log(p)-(1-p)*np.log(1-p)).mean())
        scores.append((score,i))
    return [i for _,i in sorted(scores,reverse=True)[:budget]]

def cellpose_instances(images,device):
    """Optional official Cellpose 3 pretrained nuclei inference."""
    from importlib.metadata import version
    if not version("cellpose").startswith("3."):
        raise RuntimeError("This adapter expects Cellpose 3.x; use a separate compatible runtime.")
    from cellpose import models
    model=models.Cellpose(gpu=device.type=="cuda",model_type="nuclei")
    predictions=[model.eval(x,channels=[0,0],diameter=None)[0] for x in images]
    if any(p.shape!=x.shape for x,p in zip(images,predictions)):
        raise ValueError("Cellpose prediction does not match native field geometry.")
    return predictions

# ======================= 04. Native-grid object evidence ========================
def instance_size_rows(reference,prediction,threshold=.5):
    """One row per annotated object; pixel area because spacing is unavailable."""
    ids,_,matches=match_instances(reference,prediction,threshold)
    by_id={int(i):(int(j),float(iou)) for i,j,iou in matches}
    unique,counts=np.unique(reference[reference>0],return_counts=True)
    area=dict(zip(unique,counts))
    return [{"reference_instance_id":int(i),"reference_area_px2":int(area[i]),
             "matched_prediction_id":by_id.get(int(i),(None,np.nan))[0],
             "matched_iou":by_id.get(int(i),(None,np.nan))[1],
             "detected":int(i) in by_id} for i in ids]



def evaluate_instance_fields(fields, predictions, method, source, threshold=.5):
    """Score one instance method and return both field and reference-object rows."""

    case_rows, object_rows = [], []
    for (field_id, _, reference), prediction in zip(fields, predictions, strict=True):
        identity = {"field_id": field_id, "method": method, "source": source}
        case_rows.append({**identity, **instance_metrics(reference, prediction, threshold)})
        object_rows.extend({**identity, **row} for row in instance_size_rows(reference, prediction, threshold))
    return case_rows, object_rows


def evaluate_weak_fields(fields, model, device, condition, source, threshold=.5,
                         *, preview_count=0, preview_figsize=(12, 3.5)):
    """Score a fixed weak-supervision model on the requested image fields."""
    rows = []
    model.eval()
    with torch.no_grad():
        return _evaluate_weak_fields(fields, model, device, condition, source, threshold,
                                     preview_count, preview_figsize)


def _evaluate_weak_fields(fields, model, device, condition, source, threshold,
                          preview_count, preview_figsize):
    rows = []
    for field_id, image, reference in fields:
        logits = native_logits(model, image, device)
        target = torch.from_numpy((reference > 0)[None, None]).float()
        probability = logits[0].sigmoid().numpy()
        prediction = probability >= threshold
        if len(rows) < preview_count:
            preview_mask(image, reference > 0, probability, threshold,
                         title=f"{condition} | {field_id}", figsize=preview_figsize)
        rows.append(dict(field_id=field_id, condition=condition, source=source,
                         loss=float(loss_value(logits[None], target)),
                         **binary_metrics(reference > 0, prediction)))
    return rows


@torch.no_grad()
def evaluate_radial_fields(fields, model, device, source, *, rays=16,
                           preview_count=0, preview_figsize=(12, 3.5)):
    """Score the fixed radial model on native fields and report objectness BCE.

    BCE matches its Validation loss, not the joint sampled ray-regression
    training objective. Instance matching uses IoU >= 0.5.
    """
    model.eval()
    rows, objects = [], []
    for field_id, image, reference in fields:
        logits = native_logits(model, image, device, radial=True)
        prediction = decode_radial(logits[0].sigmoid().numpy(), logits[1:].numpy())
        obj, _ = radial_targets(reference, rays=rays)
        identity = dict(field_id=field_id, method="radial_teaching", source=source)
        rows.append(dict(identity, loss=float(F.binary_cross_entropy_with_logits(
            logits[0], torch.from_numpy(obj).float())), **instance_metrics(reference, prediction, .5)))
        objects.extend(dict(identity, **row) for row in instance_size_rows(reference, prediction, .5))
        if len(rows) <= preview_count:
            preview_mask(image, reference, prediction, title=f"Radial | {field_id}",
                         instance=True, figsize=preview_figsize)
    return rows, objects


# ======================= 04. Selected field fits and evidence ======================
def field_fit_path(folder, tag):
    """Return the local selected-weight path; latest epoch state is separate."""
    return Path(folder) / "selected" / f"{tag}.pt"


def field_cohort_identity(manifest):
    """Identify the actual field split, image groups and reference dimensions."""
    return sha256(manifest.sort_values("field_id").to_csv(index=False).encode()).hexdigest()


def save_field_fit(folder, tag, model, history, manifest, *, configuration,
                   labelled_ids=None, annotation_count=None, annotation_unit=None,
                   parent_fit_id=None):
    """Save a selected model and its actual configuration, never raw images."""
    path = field_fit_path(folder, tag)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = dict(tag=tag, configuration=configuration, cohort=field_cohort_identity(manifest),
                  fit_id=uuid4().hex, selected_epoch=int(history.attrs["selected_epoch"]),
                  labelled_ids=list(labelled_ids or []), annotation_count=annotation_count,
                  annotation_unit=annotation_unit, parent_fit_id=parent_fit_id)
    history.to_csv(path.with_suffix(".csv"), index=False)
    atomic_torch_save({"record":record,
                       "state_dict":{k:v.detach().cpu().clone() for k,v in model.state_dict().items()}},
                      path)
    return record


def read_field_fit(folder, tag, manifest):
    """Read a trusted local selected fit; reject a changed field cohort or parent."""
    path = field_fit_path(folder, tag)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    record = saved["record"]
    if record["tag"] != tag or record["cohort"] != field_cohort_identity(manifest):
        raise ValueError(f"Incompatible selected field fit: {tag}")
    if tag == "active_dense":
        parent = torch.load(field_fit_path(folder, "dense"), map_location="cpu",
                            weights_only=True)["record"]
        if parent["cohort"] != record["cohort"] or parent["fit_id"] != record["parent_fit_id"]:
            raise ValueError("Active acquisition requires the current initial dense fit.")
    history = pd.read_csv(path.with_suffix(".csv"))
    if record["selected_epoch"] not in history.epoch.values:
        raise ValueError("Selected epoch is absent from the stored field history.")
    history.attrs["selected_epoch"] = record["selected_epoch"]
    return saved, record, history


def load_field_fit(folder, tag, manifest, device):
    """Rebuild the original radial or semantic architecture from its selected weights."""
    saved, record, history = read_field_fit(folder, tag, manifest)
    config = record["configuration"]
    with torch.random.fork_rng(devices=[]):
        model = (RadialNet(rays=config["rays"], model_kwargs=config["model_kwargs"])
                 if tag == "radial" else UNet(**config["model_kwargs"]))
    model.load_state_dict(saved["state_dict"], strict=True)
    return model.to(device).eval(), record, history
