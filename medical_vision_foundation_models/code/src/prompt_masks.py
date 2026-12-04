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
    def __init__(self,dimension=2):
        super().__init__()
        conv=nn.Conv2d if dimension==2 else nn.Conv3d
        self.image=nn.Sequential(conv(1,12,3,padding=1),nn.GELU())
        self.prompt=nn.Sequential(conv(3,12,5,padding=2),nn.GELU())
        self.decoder=nn.Sequential(conv(24,16,5,padding=2),nn.GELU(),conv(16,1,1))
    def forward(self,image,prompt):
        return self.decoder(torch.cat((self.image(image),self.prompt(prompt)),1))


def loss(logits,y):
    p=logits.sigmoid()
    dims=tuple(range(1,p.ndim))
    dice=(2*(p*y).sum(dims)+1)/(p.sum(dims)+y.sum(dims)+1)
    return F.binary_cross_entropy_with_logits(logits,y)+1-dice.mean()


def scores(mask,pred,spacing=None):
    a,b=np.asarray(mask,bool),np.asarray(pred,bool)
    i=(a&b).sum()
    total=a.sum()+b.sum()
    union=(a|b).sum()
    row={"dice":float(2*i/total) if total else 1.,
         "iou":float(i/union) if union else 1.,"hd95":float("nan")}
    if spacing is not None and a.any() and b.any():
        sa=a^binary_erosion(a)
        sb=b^binary_erosion(b)
        da=distance_transform_edt(~sa,sampling=spacing)[sb]
        db=distance_transform_edt(~sb,sampling=spacing)[sa]
        row["hd95"]=float(max(np.quantile(da,.95),np.quantile(db,.95)))
    return row


def train_prompt(dimension,device,epochs=4):
    model=PromptNet(dimension).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    for epoch in range(epochs):
        for i in range(32):
            image,mask,other=sample(i,dimension)
            prompt=prompt_maps(mask,other,"both" if i%2 else "point")
            x=torch.tensor(image,device=device)[None,None]
            p=torch.tensor(prompt,device=device)[None]
            y=torch.tensor(mask,device=device).float()[None,None]
            opt.zero_grad()
            value=loss(model(x,p),y)
            value.backward()
            opt.step()
    return model.eval()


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
