# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Synthetic prompt geometry, conditional masks and spatial metrics."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.ndimage import binary_erosion, distance_transform_edt


def sample(seed,dimension=2,n=32):
    rng=np.random.default_rng(seed)
    grid=np.indices((n,)*dimension)
    centres=rng.integers(9,n-9,size=(2,dimension))
    radii=rng.integers(3,6,size=(2,dimension))
    masks=np.stack([(((grid-c.reshape((-1,)+(1,)*dimension))/
                    r.reshape((-1,)+(1,)*dimension))**2).sum(0)<=1
                    for c,r in zip(centres,radii)])
    image=np.clip(.12+.65*masks.any(0)+rng.normal(0,.04,(n,)*dimension),0,1)
    return image.astype("float32"),masks[0],masks[1]


def prompt_maps(mask,other,mode="point",shift=0):
    """Array axis order (y,x) or (z,y,x); oracle source explicitly recorded."""
    if mask.shape != other.shape or mask.ndim not in (2, 3):
        raise ValueError("Prompt masks need aligned 2D or 3D coordinates.")
    if mode not in ("point", "wrong", "both", "box", "none"):
        raise ValueError(f"Unknown spatial prompt mode: {mode}.")
    pos=np.zeros(mask.shape,np.float32)
    neg=pos.copy()
    box=pos.copy()
    pts=np.argwhere(mask)
    if not len(pts) or mode=="none":
        return np.stack((pos,neg,box))
    if mode=="wrong":
        pts=np.argwhere(other & ~mask)
        if not len(pts):
            return np.stack((pos,neg,box))
    point=pts[len(pts)//2]
    point=np.clip(point+shift,0,np.array(mask.shape)-1)
    if mode in ("point","wrong","both"):
        pos[tuple(point)]=1
        negatives=np.argwhere(other & ~mask)
        if len(negatives) and mode!="wrong":
            neg[tuple(negatives[len(negatives)//2])]=1
    if mode in ("box","both"):
        lo=np.maximum(pts.min(0)+shift,0)
        hi=np.minimum(pts.max(0)+shift+1,mask.shape)
        if np.all(hi>lo):
            box[tuple(slice(a,b) for a,b in zip(lo,hi))]=1
    return np.stack((pos,neg,box))


def resize_point(xy,original_hw,resized_hw):
    scale=np.asarray(resized_hw[::-1])/np.asarray(original_hw[::-1])
    return (np.asarray(xy)+.5)*scale-.5


def inverse_point(xy,original_hw,resized_hw):
    scale=np.asarray(resized_hw[::-1])/np.asarray(original_hw[::-1])
    return (np.asarray(xy)+.5)/scale-.5


def voxel_to_world(ijk,affine):
    return (np.asarray(affine)@np.r_[ijk,1])[:3]


class PromptNet(nn.Module):
    def __init__(self,dimension=2,width=12,decoder_width=16,depth=1,normalization="none",dropout=0.):
        super().__init__()
        if dimension not in (2,3) or min(width,decoder_width,depth)<1 or not 0<=dropout<1:raise ValueError("Invalid prompt architecture.")
        if normalization not in ("none","batch","group"):raise ValueError("Unknown normalization.")
        conv=nn.Conv2d if dimension==2 else nn.Conv3d
        norm=nn.BatchNorm2d if dimension==2 else nn.BatchNorm3d
        drop=nn.Dropout2d if dimension==2 else nn.Dropout3d
        def block(i,o,k):
            layers=[conv(i,o,k,padding=k//2)]
            if normalization=="batch":layers.append(norm(o))
            elif normalization=="group":layers.append(nn.GroupNorm(1,o))
            layers.append(nn.GELU())
            if dropout:layers.append(drop(dropout))
            return layers
        self.image=nn.Sequential(*block(1,width,3))
        self.prompt=nn.Sequential(*block(3,width,5))
        self.decoder=nn.Sequential(*block(2*width,decoder_width,5),
            *(layer for _ in range(depth-1) for layer in block(decoder_width,decoder_width,5)),conv(decoder_width,1,1))
    def forward(self,image,prompt=None):
        if prompt is None:image,prompt=image[:,:1],image[:,1:]
        return self.decoder(torch.cat((self.image(image),self.prompt(prompt)),1))


def loss(logits,y,bce_weight=1.,dice_weight=1.):
    if min(bce_weight,dice_weight)<0 or bce_weight+dice_weight<=0:raise ValueError("Invalid loss weights.")
    p=logits.sigmoid()
    dims=tuple(range(1,p.ndim))
    dice=(2*(p*y).sum(dims)+1)/(p.sum(dims)+y.sum(dims)+1)
    return bce_weight*F.binary_cross_entropy_with_logits(logits,y)+dice_weight*(1-dice.mean())


def scores(mask,pred,spacing=None,*,names=("dice","iou","hd95")):
    a,b=np.asarray(mask,bool),np.asarray(pred,bool)
    if a.shape!=b.shape:raise ValueError("Reference/prediction geometry differs.")
    if spacing is not None:
        spacing = np.asarray(spacing, dtype=float)
        if spacing.shape != (a.ndim,) or not np.isfinite(spacing).all() or (spacing <= 0).any():
            raise ValueError("Invalid physical spacing.")
    i=(a&b).sum()
    total=a.sum()+b.sum()
    union=(a|b).sum()
    row={"dice":float(2*i/total) if total else 1.,
         "iou":float(i/union) if union else 1.,"hd95":float("nan"),
         "precision":float(i/b.sum()) if b.any() else 0.,
         "recall":float(i/a.sum()) if a.any() else 0.}
    if "hd95" in names and spacing is not None and a.any() and b.any():
        sa=a^binary_erosion(a)
        sb=b^binary_erosion(b)
        da=distance_transform_edt(~sa,sampling=spacing)[sb]
        db=distance_transform_edt(~sb,sampling=spacing)[sa]
        row["hd95"]=float(max(np.quantile(da,.95),np.quantile(db,.95)))
    if set(names)-set(row) or len(set(names))!=len(tuple(names)):raise ValueError("Unknown/duplicate mask metric.")
    return {k:row[k] for k in names}


def prompt_dataset(dimension,ids):
    x,y=[],[]
    for i in ids:
        image,mask,other=sample(i,dimension)
        x.append(np.concatenate([image[None],prompt_maps(mask,other,"both" if i%2 else "point")]))
        y.append(mask[None])
    return np.asarray(x,np.float32),np.asarray(y,np.float32)


def text_dataset(ids):
    x,y=[],[]
    for i in ids:
        im,a,b=sample(i,2)
        objects=sorted([a,b],key=lambda mask:np.argwhere(mask)[:,1].mean())
        coord=np.broadcast_to(np.linspace(-1,1,im.shape[1],dtype=np.float32),im.shape)
        for token in (0,1):
            x.append(np.stack([im,coord,np.full_like(im,token)]));y.append(objects[token][None])
    return np.asarray(x,np.float32),np.asarray(y,np.float32)


def text_model(width=16,depth=2,dropout=0.,normalization="none"):
    if min(width,depth)<1 or not 0<=dropout<1 or normalization not in ("none","batch","group"):raise ValueError("Invalid text decoder.")
    layers=[];cin=3
    for _ in range(depth):
        layers.append(nn.Conv2d(cin,width,5,padding=2))
        if normalization=="batch":layers.append(nn.BatchNorm2d(width))
        elif normalization=="group":layers.append(nn.GroupNorm(1,width))
        layers.append(nn.GELU())
        if dropout:layers.append(nn.Dropout2d(dropout))
        cin=width
    return nn.Sequential(*layers,nn.Conv2d(width,1,1))


def train_prompt(dimension,device,epochs=4,*,model_options=None,options=None,checkpoint=None,output=None,return_history=False):
    from foundation_training import train_loop
    model=PromptNet(dimension,**(model_options or {})).to(device)
    x,y=prompt_dataset(dimension,range(32));validation=prompt_dataset(dimension,range(80,90))
    h,c=train_loop(model,x,y,device,epochs=epochs,batch=1,lr=.003,task="segmentation",
        validation=validation,options=options,checkpoint=checkpoint,output=output,tag=f"05_prompt_{dimension}d",
        prepare=lambda a,b:(torch.as_tensor(a,device=device),torch.as_tensor(b,device=device)))
    return (model,h,c) if return_history else model


def sam_predict(image,points,labels,box,device,revision=None):
    """Optional official SAM inference, not free-text or 3D inference."""
    from transformers import SamModel, SamProcessor
    from huggingface_hub import HfApi
    name="facebook/sam-vit-base"
    revision=revision or HfApi().model_info(name).sha
    proc=SamProcessor.from_pretrained(name,revision=revision)
    model=SamModel.from_pretrained(name,revision=revision).to(device).eval()
    kwargs={}
    if points is not None:
        kwargs.update(input_points=[[points]],input_labels=[[labels]])
    if box is not None:
        kwargs["input_boxes"]=[[box]]
    inputs=proc(image,return_tensors="pt",**kwargs).to(device)
    with torch.inference_mode():
        out=model(**inputs,multimask_output=True)
    masks=proc.image_processor.post_process_masks(out.pred_masks.cpu(),
        inputs["original_sizes"].cpu(),inputs["reshaped_input_sizes"].cpu())[0]
    best=int(out.iou_scores[0,0].argmax())
    return masks[0,best].numpy(),revision

