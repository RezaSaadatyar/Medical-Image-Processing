# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Synthetic sparse-view 3D+t mask completion and physical-space evaluation."""
import numpy as np
from scipy.ndimage import distance_transform_edt, zoom
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes
import torch
from torch import nn


# ============================== 01. Heart Proxy ==============================
def heart_proxy(n=24,phases=8,seed=0,spacing=(2.,2.,2.)):
    """One synthetic chamber; not four-chamber or a physiological twin."""
    rng=np.random.default_rng(seed); z,y,x=np.mgrid[-1:1:complex(0,n),-1:1:complex(0,n),-1:1:complex(0,n)]
    a=.53+rng.uniform(-.06,.06); b=.63+rng.uniform(-.06,.06); c=.78+rng.uniform(-.05,.05)
    phase=np.arange(phases)/phases; scale=1-.18*(1-np.cos(2*np.pi*phase))/2
    dense=np.array([((x/(a*s))**2+(y/(b*s))**2+(z/(c*s))**2<=1) for s in scale])
    return dense,phase,np.diag([*spacing,1.])


# ============================= 02. Sparse Views ==============================
def sparse_views(mask):
    observed=np.zeros_like(mask,dtype=bool); n=mask.shape[-1]
    observed[:,::max(1,n//5),:,:]=True; observed[:,:,:,n//2]=True
    return mask & observed,observed


# ============================ 03. Signed Distance ============================
def signed_distance(mask,spacing):
    return distance_transform_edt(~mask,sampling=spacing)-distance_transform_edt(mask,sampling=spacing)


# ======================== 04. Interpolation Baseline =========================
def interpolation_baseline(sparse,observed):
    planes=np.flatnonzero(observed[0].all((1,2)))
    if len(planes)<2: raise ValueError('At least two fully observed planes required')
    result=np.zeros_like(sparse,dtype=float)
    for t in range(len(sparse)):
        d=np.stack([signed_distance(sparse[t,z],(1.,1.)) for z in planes])
        for z in range(sparse.shape[1]):
            hi=np.searchsorted(planes,z); lo=max(0,hi-1); hi=min(hi,len(planes)-1)
            if lo==hi: result[t,z]=d[lo]
            else:
                w=(z-planes[lo])/(planes[hi]-planes[lo]); result[t,z]=(1-w)*d[lo]+w*d[hi]
    return np.where(observed,sparse,result<0)


# ============================ 05. World Vertices =============================
def world_vertices(vertices,affine):
    return vertices@affine[:3,:3].T+affine[:3,3]


# ================================= 06. Mesh ==================================
def mesh(mask,affine):
    if not mask.any() or mask.all(): raise ValueError('Both foreground and background required')
    vertices,faces,_,_=marching_cubes(mask.astype(float),.5)
    return world_vertices(vertices,affine),faces


# =========================== 07. Geometry Metrics ============================
def geometry_metrics(ref,pred,observed,affine):
    if ref.shape!=pred.shape or ref.shape!=observed.shape: raise ValueError('Geometry mismatch')
    voxel_mm3=abs(np.linalg.det(affine[:3,:3])); rows=[]
    for t,(r,p,o) in enumerate(zip(ref,pred,observed)):
        denom=r.sum()+p.sum(); row=dict(phase_index=t,dice=2*(r&p).sum()/denom if denom else 1.,observed_error=float((r[o]!=p[o]).mean()) if o.any() else np.nan,unobserved_error=float((r[~o]!=p[~o]).mean()) if (~o).any() else np.nan,ref_ml=float(r.sum()*voxel_mm3/1000),pred_ml=float(p.sum()*voxel_mm3/1000))
        if r.any() and p.any() and not r.all() and not p.all():
            a,_=mesh(r,affine); b,_=mesh(p,affine); ab=cKDTree(b).query(a)[0]; ba=cKDTree(a).query(b)[0]
            row.update(asd_mm=float((ab.mean()+ba.mean())/2),hd95_mm=float(max(np.quantile(ab,.95),np.quantile(ba,.95))))
        else: row.update(asd_mm=np.nan,hd95_mm=np.nan)
        rows.append(row)
    return rows


# ============================= 08. Completionnet =============================
from mip07_training import conv_layers, fit_task, optimizer_for, metric_names, average, preview_image

class CompletionNet(nn.Module):
    """Condition on sparse occupancy, observation mask and periodic phase."""
    def __init__(self,latent=0,channels=(12,12),normalization="none",dropout=0.):
        super().__init__(); self.latent=latent
        self.net=conv_layers(4+latent,1,channels,dim=3,normalization=normalization,dropout=dropout)
    def forward(self,sparse,observed,phase,z=None):
        phase=phase.reshape(-1,1,1,1,1); spatial=sparse.shape[2:]
        parts=[sparse,observed,torch.sin(2*torch.pi*phase).expand(-1,1,*spatial),torch.cos(2*torch.pi*phase).expand(-1,1,*spatial)]
        if self.latent:
            if z is None: raise ValueError('Latent code required')
            parts.append(z[:,:,None,None,None].expand(-1,-1,*spatial))
        return self.net(torch.cat(parts,1))


# ========================== 09. Conditionalshapevae ==========================
class ConditionalShapeVAE(nn.Module):
    def __init__(self,latent=4,channels=(12,12),normalization="none",dropout=0.,kl_weight=.01):
        super().__init__(); self.latent=latent;self.kl_weight=kl_weight
        self.encoder=nn.Sequential(nn.Conv3d(3,8,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool3d(2),nn.Flatten(),nn.Linear(64,2*latent))
        self.decoder=CompletionNet(latent,channels,normalization,dropout)
    def extra_repr(self):
        return f"latent={self.latent}, kl_weight={self.kl_weight}"

    def loss(self,s,o,p,truth):
        mu,lv=self.encoder(torch.cat([s,o,truth],1)).chunk(2,1); lv=lv.clamp(-10,8)
        z=mu+torch.exp(.5*lv)*torch.randn_like(mu); logits=self.decoder(s,o,p,z)
        unknown=~o.bool(); recon=nn.functional.binary_cross_entropy_with_logits(logits[unknown],truth[unknown]); kl=-.5*(1+lv-mu.square()-lv.exp()).sum(1).mean()
        return recon+self.kl_weight*kl
    def sample(self,s,o,p):
        z=torch.randn(len(s),self.latent,device=s.device)
        return torch.where(o.bool(),s,torch.sigmoid(self.decoder(s,o,p,z)))


# ============================== 10. Phase Scale ==============================
def phase_scale(phase):
    return 1-.18*(1-np.cos(2*np.pi*np.asarray(phase)))/2


# ============================= 11. Radial Motion =============================
def radial_motion(shape,spacing,phase_from,phase_to):
    """Known analytic ellipsoid scale deformation, in physical mm (z,y,x)."""
    coords=np.moveaxis(np.indices(shape,dtype=float),0,-1)
    world=(coords-(np.asarray(shape)-1)/2)*np.asarray(spacing)
    scale=float(phase_scale(phase_to)/phase_scale(phase_from))
    return (scale-1)*world,scale**3


# =========================== 12. Warp Mask Scaling ===========================
def warp_mask_scaling(mask,phase_from,phase_to):
    """Pull target grid back to source by inverse isotropic scale about centre."""
    from scipy.ndimage import affine_transform
    scale=float(phase_scale(phase_to)/phase_scale(phase_from))
    centre=(np.asarray(mask.shape)-1)/2
    return affine_transform(mask.astype(float),np.eye(3)/scale,offset=centre-centre/scale,order=0,mode='constant')>=.5


def completion_evaluator(model, tensors, device):
    """Construct the loss, preview and case-mean evaluation for any fixed split."""
    generative=isinstance(model,ConditionalShapeVAE)
    def loss(item):
        s,o,d,p=tensors(item)
        if generative:return model.loss(s,o,p,d)
        unknown=~o.bool();return nn.functional.binary_cross_entropy_with_logits(model(s,o,p)[unknown],d[unknown])
    def prediction(item):
        s,o,d,p=tensors(item)
        if generative:
            z=torch.randn(1,model.latent,device=device).repeat(len(p),1)
            prob=torch.where(o.bool(),s,model.decoder(s,o,p,z).sigmoid())
        else:prob=torch.where(o.bool(),s,model(s,o,p).sigmoid())
        return s,o,d,prob
    def evaluate(items):
        rows=[];losses=[]
        for item in items:
            losses.append(float(loss(item)));s,o,d,prob=prediction(item)
            a=d.bool();b=prob>=.5;unknown=~o.bool()
            rows.append(dict(dice=float(2*(a&b).sum()/(a.sum()+b.sum()).clamp_min(1)),
                unobserved_error=float((a[unknown]!=b[unknown]).float().mean()),
                unknown_brier=float((prob[unknown]-d[unknown]).square().mean())))
        return np.mean(losses),average(rows)
    return loss, prediction, evaluate


def fit_completion(model,train,val,tensors,device,*,options=None,epochs=4,seed=2026,checkpoint=None,output_dir=None,tag="07_completion"):
    cfg=dict(options or {});model.to(device);opt=optimizer_for(model.parameters(),cfg)
    names=metric_names(cfg,("dice","unobserved_error","unknown_brier"),"dice")
    loss, prediction, evaluate_items = completion_evaluator(model, tensors, device)
    def train_epoch(update,epoch,rng):return np.mean([update(lambda:loss(train[i])) for i in rng.permutation(len(train))])
    def evaluate(split):
        return evaluate_items(train if split == "train" else val)
    from core.training_config import preview_examples, preview_path
    preview_selection, figure_dir = preview_examples(len(val), cfg, output_dir)
    def preview(m, epoch):
        for index in preview_selection:
            figure_path = preview_path(figure_dir, tag, epoch, index=index if len(preview_selection)>1 else None)
            with torch.no_grad():s,o,d,prob=prediction(val[index])
            k=s.shape[-3]//2
            preview_image([a[0,0,k].cpu().numpy() for a in (s,d,prob)],["Sparse","Reference","Prediction"],figure_path,
                epoch=epoch, figsize=cfg.get("preview_figsize"))
    return fit_task(model,opt,cfg,train_epoch=train_epoch,evaluate=evaluate,identity=[train,val],names=names,epochs=epochs,seed=seed,device=device,checkpoint=checkpoint,preview=preview)
