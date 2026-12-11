# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Binary logit losses with defined reductions and sparse-label support."""

import torch
from torch.nn import functional as F
from scipy import ndimage as ndi
import numpy as np

# ==================== 01. Region and boundary objectives =====================
def loss_value(logits,target,kind="bce_dice",valid=None,*,focal_alpha=.75,focal_gamma=2.,tversky_alpha=.3,tversky_beta=.7,boundary_weight=.1,dice_weight=1.,bce_weight=1.):
    """Input and target N,1,...; binary float target, never pre-sigmoid logits."""
    if isinstance(logits,(tuple,list)):
        return sum(loss_value(z,target,kind,valid,focal_alpha=focal_alpha,focal_gamma=focal_gamma,tversky_alpha=tversky_alpha,tversky_beta=tversky_beta,boundary_weight=boundary_weight,dice_weight=dice_weight,bce_weight=bce_weight) for z in logits)/len(logits)
    if logits.shape!=target.shape:
        raise ValueError("Logit and target grids differ.")
    z,y=logits.float(),target.float()
    p=z.sigmoid()
    if valid is not None:
        if valid.shape!=target.shape or not bool(valid.any()):
            raise ValueError("Sparse loss requires observed labels.")
        z,y,p=z[valid],y[valid],p[valid]
    bce=F.binary_cross_entropy_with_logits(z,y)
    if kind=="bce": return bce
    if kind=="ce":
        # Equivalent binary softmax CE with background logit fixed at zero.
        # Sparse boolean indexing flattens the tensor; use the equivalent BCE.
        if valid is not None:return bce
        return F.cross_entropy(torch.cat([torch.zeros_like(z),z],dim=1),y[:,0].long())
    if kind=="focal":
        pt=p*y+(1-p)*(1-y)
        weight=focal_alpha*y+(1-focal_alpha)*(1-y)
        return (weight*(1-pt).pow(focal_gamma)*F.binary_cross_entropy_with_logits(z,y,reduction="none")).mean()
    axes=tuple(range(1,y.ndim))
    if not axes:
        axes=(0,)
    tp=(p*y).sum(dim=axes)
    fp=(p*(1-y)).sum(dim=axes)
    fn=((1-p)*y).sum(dim=axes)
    dice=(2*tp+1e-6)/(2*tp+fp+fn+1e-6)
    if kind=="dice": return 1-dice.mean()
    if kind=="tversky":
        return 1-((tp+1e-6)/(tp+tversky_alpha*fp+tversky_beta*fn+1e-6)).mean()
    if kind=="boundary":
        if valid is not None:
            raise ValueError("Boundary loss requires dense labels.")
        distances=[]
        for mask in y.detach().cpu().numpy()[:,0]:
            if mask.any() and not mask.all():
                d=ndi.distance_transform_edt(~mask.astype(bool))-ndi.distance_transform_edt(mask.astype(bool))
                d=d/max(1,np.abs(d).max())
            else:
                d=np.zeros_like(mask)
            distances.append(d)
        d=torch.as_tensor(np.stack(distances)[:,None],device=p.device,dtype=p.dtype)
        return bce_weight*bce+dice_weight*(1-dice.mean())+boundary_weight*(p*d).mean()
    if kind=="bce_dice": return bce_weight*bce+dice_weight*(1-dice.mean())
    raise ValueError(f"Unknown objective: {kind}")

