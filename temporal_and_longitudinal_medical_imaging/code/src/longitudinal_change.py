# ==================== Presented by: Reza Saadatyar (2026) ======================
"""Known longitudinal change, registration, shared encoders and stable controls."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
import torch
from torch import nn
from torch.nn import functional as F

from timebase import split_groups

# ======================= 01. Independent Visit Pairs =========================
def make_pairs(family="brain",n=30,seed=66):
    """Generate independent fictional pairs; known change on baseline grid."""
    if family not in ("retina","brain","tumour") or n<9:
        raise ValueError("Unknown family or insufficient subjects.")
    dim=2 if family=="retina" else 3
    shape=(48,48) if dim==2 else (24,32,32)
    rng=np.random.default_rng(seed)
    axes=np.indices(shape,dtype=float)
    centre=np.array(shape)/2
    spacing=np.array([.2,.2]) if dim==2 else np.array([2.,1.,1.])
    ids=np.array([f"{family}_sim_{i:03d}" for i in range(n)])
    stable_ids=ids[np.arange(n)%3==0]
    changing_ids=ids[np.arange(n)%3!=0]
    assignments={**split_groups(stable_ids,seed),**split_groups(changing_ids,seed+1)}
    rows=[]
    for i,identity in enumerate(ids):
        distance=np.sqrt(sum((axes[k]-centre[k])**2 for k in range(dim)))
        # Fixed background structure independent of the changing object.
        stable=ndi.gaussian_filter(rng.normal(size=shape),1)
        stable=(stable-stable.min())/(stable.max()-stable.min())
        stable=.1+.35*stable
        r0=rng.uniform(4.2,6.5)
        is_stable=i%3==0
        delta=0 if is_stable else rng.choice([-1,1])*rng.uniform(.8,2.0)
        r1=r0+delta
        mask0=distance<=r0
        mask1=distance<=r1
        first=np.clip(stable+.45*mask0+rng.normal(0,.025,shape),0,1)
        second=np.clip(stable+.45*mask1+rng.normal(0,.025,shape),0,1)
        shift=rng.integers(-2,3,size=dim)
        shifted=ndi.shift(second,shift,order=1,mode="constant",cval=.2)
        follow_mask=ndi.shift(mask1.astype(np.uint8),shift,order=0,mode="constant",cval=0)>0
        rows.append({"subject_id":identity,"split":assignments[identity],"family":family,
                     "day0":0,"day1":int(rng.integers(30,401)),
                     "first":first.astype(np.float32),"second":shifted.astype(np.float32),
                     "mask0":mask0,"mask1_fixed":mask1,"mask1_moving":follow_mask,
                     "reference_change":mask0^mask1,"true_shift_axis":shift,
                     "stable_control":is_stable,"spacing_axis":spacing})
    return rows

def elapsed_days(day0,day1):
    days=float(day1)-float(day0)
    if not np.isfinite(days) or days<=0:
        raise ValueError("Follow-up must occur after baseline.")
    return days

def estimate_shift(fixed,moving):
    """FFT phase correlation returns the moving-to-fixed array shift."""
    if fixed.shape!=moving.shape or not np.isfinite(fixed).all() or not np.isfinite(moving).all():
        raise ValueError("Expected finite matched array grids.")
    a=np.fft.fftn(fixed-fixed.mean()); b=np.fft.fftn(moving-moving.mean())
    cross=a*b.conj()
    cross/=np.maximum(np.abs(cross),1e-10)
    index=np.array(np.unravel_index(np.argmax(np.abs(np.fft.ifftn(cross))),fixed.shape))
    size=np.asarray(fixed.shape)
    return np.where(index>size//2,index-size,index)

def align_pair(row):
    shift=estimate_shift(row["first"],row["second"])
    image=ndi.shift(row["second"],shift,order=1,mode="constant",cval=np.nan)
    valid=np.isfinite(image)
    return image,valid,shift

# ===================== 02. Change and Physical Measurements ==================
def change_metrics(pred,reference,valid):
    pred,ref,v=map(lambda x:np.asarray(x,bool),(pred,reference,valid))
    if pred.shape!=ref.shape or ref.shape!=v.shape or not v.any():
        raise ValueError("Change reference or valid support mismatch.")
    p,r=pred[v],ref[v]
    tp=int((p&r).sum())
    den=int(p.sum()+r.sum())
    negatives=int((~r).sum())
    return {"dice":2*tp/den if den else 1.,
            "sensitivity":tp/int(r.sum()) if r.any() else np.nan,
            "false_positive_voxel_rate":int((p&~r).sum())/negatives if negatives else np.nan,
            "false_change_present":bool(p.any()) if not r.any() else None,
            "coverage":float(v.mean())}

def measure_change(mask0,mask1,spacing_axis,days):
    a,b=np.asarray(mask0,bool),np.asarray(mask1,bool)
    spacing=np.asarray(spacing_axis,float)
    if a.shape!=b.shape or spacing.shape!=(a.ndim,) or not np.isfinite(spacing).all() or (spacing<=0).any():
        raise ValueError("Expected matched masks with calibrated spatial axes.")
    if not np.isfinite(days) or days<=0:
        raise ValueError("Positive elapsed visit days required.")
    scale=float(np.prod(spacing))
    initial=float(a.sum()*scale); final=float(b.sum()*scale)
    return {"baseline":initial,"followup":final,"signed_change":final-initial,
            "absolute_change":abs(final-initial),"change_per_day":(final-initial)/days,
            "unit":"mm2" if a.ndim==2 else "mm3"}

def subtract_maps(row):
    aligned,valid,shift=align_pair(row)
    # Report on common valid overlap; outside-field is not a negative label.
    return np.abs(row["first"]-row["second"]),np.abs(row["first"]-aligned),valid,shift

def translation_jacobian(shape):
    """Rigid translation has identity spatial derivative and determinant one."""
    return np.ones(shape,dtype=np.float32)

def smallest_detectable_change(differences):
    """Paired stable repeated-measurement error under independent repeat assumptions."""
    d=np.asarray(differences,float)
    if len(d)<2 or not np.isfinite(d).all():
        return {"bias":np.nan,"sd_difference":np.nan,"sdc_95":np.nan}
    sd=float(d.std(ddof=1))
    return {"bias":float(d.mean()),"sd_difference":sd,"sdc_95":1.96*sd}

# ======================= 03. Shared-Encoder Change Network ===================
class SiameseChange(nn.Module):
    """Shared spatial encoder, signed and absolute feature differences."""
    def __init__(self,dim=2):
        super().__init__()
        conv=nn.Conv2d if dim==2 else nn.Conv3d
        self.encoder=nn.Sequential(conv(1,8,3,padding=1),nn.ReLU(),
                                   conv(8,16,3,padding=1),nn.ReLU())
        self.decoder=nn.Sequential(conv(32,16,3,padding=1),nn.ReLU(),conv(16,1,1))
    def forward(self,a,b):
        ha,hb=self.encoder(a),self.encoder(b)
        return self.decoder(torch.cat((hb-ha,(hb-ha).abs()),dim=1))

def pair_tensors(rows,device):
    first=[]; second=[]; labels=[]; masks=[]
    for row in rows:
        aligned,valid,_=align_pair(row)
        first.append(row["first"])
        second.append(np.where(valid,aligned,0.))
        labels.append(row["reference_change"])
        masks.append(valid)
    return tuple(torch.tensor(np.asarray(x)[:,None],dtype=torch.float32,device=device)
                 for x in (first,second,labels,masks))

def masked_change_loss(logits,target,valid):
    if logits.shape!=target.shape or target.shape!=valid.shape or not valid.any():
        raise ValueError("Expected aligned logits, reference and support.")
    keep=valid.bool()
    z,y=logits[keep],target[keep]
    prob=z.sigmoid()
    dice=(2*(prob*y).sum()+1)/(prob.sum()+y.sum()+1)
    return F.binary_cross_entropy_with_logits(z,y)+(1-dice)

@torch.inference_mode()
def predict_change(model,rows,device):
    model.eval()
    results=[]
    for row in rows:
        a,b,y,v=pair_tensors([row],device)
        prediction=model(a,b).sigmoid()[0,0].cpu().numpy()>=.5
        results.append(change_metrics(prediction,row["reference_change"],v[0,0].cpu().numpy()))
    return results

def fit_change(rows,device,checkpoint,epochs=5,seed=66):
    train=[r for r in rows if r["split"]=="train"]
    val=[r for r in rows if r["split"]=="val"]
    if not train or not val:
        raise ValueError("Missing independent training or validation pairs.")
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    model=SiameseChange(train[0]["first"].ndim).to(device)
    optim=torch.optim.AdamW(model.parameters(),lr=1e-3)
    history=[]; best=-np.inf
    checkpoint=Path(checkpoint)
    for epoch in range(1,epochs+1):
        model.train()
        losses=[]
        indices=rng.permutation(len(train))
        for i in range(0,len(indices),2):
            a,b,y,v=pair_tensors([train[j] for j in indices[i:i+2]],device)
            optim.zero_grad(set_to_none=True)
            loss=masked_change_loss(model(a,b),y,v)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite change loss.")
            loss.backward(); optim.step()
            losses.append(float(loss.detach()))
        score=float(np.mean([r["dice"] for r in predict_change(model,val,device)]))
        history.append({"epoch":epoch,"train_loss":np.mean(losses),"val_dice":score})
        if score>best:
            best=score
            tmp=checkpoint.with_suffix(".tmp")
            torch.save({"dim":train[0]["first"].ndim,"epoch":epoch,"state_dict":model.state_dict()},tmp)
            tmp.replace(checkpoint)
    obj=torch.load(checkpoint,map_location="cpu",weights_only=True)
    model.load_state_dict(obj["state_dict"])
    return model.eval(),pd.DataFrame(history)

# ===================== 04. Explicit Real Pair Reference Route =================
def evaluate_nifti_pair(record,threshold):
    """Use supplied fixed-to-moving physical transform and independent change mask."""
    import nibabel as nib
    first=nib.load(record["baseline"]); second=nib.load(record["followup"])
    ref=nib.load(record["change_reference"])
    if len(first.shape)!=3 or len(second.shape)!=3 or first.shape!=ref.shape or not np.allclose(first.affine,ref.affine,atol=1e-4):
        raise ValueError("Independent change mask must occupy the baseline grid.")
    if any(im.header.get_xyzt_units()[0]!="mm" for im in (first,second,ref)):
        raise ValueError("All spatial affines must use mm.")
    a,b=np.asarray(first.dataobj,dtype=np.float32),np.asarray(second.dataobj,dtype=np.float32)
    x=np.asarray(record["fixed_to_moving_ras_mm"],float)
    if x.shape!=(4,4) or not np.isfinite(x).all() or not np.allclose(x[-1],[0,0,0,1]) or abs(np.linalg.det(x[:3,:3]))<1e-10:
        raise ValueError("Require a finite baseline-to-followup RAS-mm transform.")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Non-finite source images.")
    # Nibabel native array order is xyz. Both source affines are RAS+.
    mapping=np.linalg.solve(second.affine,x@first.affine)
    aligned=ndi.affine_transform(b,mapping[:3,:3],offset=mapping[:3,3],
                                 output_shape=a.shape,order=1,mode="constant",cval=np.nan)
    valid=np.isfinite(aligned)
    labels=np.asanyarray(ref.dataobj)
    if not np.isin(labels,[0,1]).all():
        raise ValueError("Independent binary change reference required.")
    score=change_metrics(np.abs(a-aligned)>=threshold,labels>0,valid)
    return {**score,"elapsed_days":elapsed_days(record["baseline_day"],record["followup_day"]),
            "affine_jacobian":float(np.linalg.det(x[:3,:3]))}
