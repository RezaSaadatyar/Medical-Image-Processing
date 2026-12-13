# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Study-specific architecture selection and MAC proxy; models are shared."""

import math
import torch
from torch import nn
from python_modules.models.segmentation import (
    conv_type, DoubleConv, resize_like, AttentionGate, ASPP, UNet, FCN,
    NestedUNet, Hybrid3D,
)

def make_model(spec):
    name=spec["model"]; w=spec.get("width",16); mode=spec.get("mode","2d")
    if name=="fcn":
        return FCN(w,**{k:spec[k] for k in ("depth","normalization","dropout") if k in spec})
    if name in {"unet","unet_no_skip","resunet","attention_unet","resunetpp","resunetpp_no_aspp"}:
        return UNet(cin=3 if mode=="25d" else 1,width=w,dim=3 if mode=="3d" else 2,
                    residual=name.startswith("resunet"),attention=name in {"attention_unet","resunetpp","resunetpp_no_aspp"},
                    se=name.startswith("resunetpp"),aspp=name=="resunetpp",skip=spec.get("skip",name!="unet_no_skip"),
                    **{k:spec[k] for k in ("depth","channels","normalization","dropout") if k in spec})
    if name in {"unetpp","unetpp_no_ds"}:
        return NestedUNet(w,deep=spec.get("deep_supervision",name=="unetpp"),
                          **{k:spec[k] for k in ("depth","normalization","dropout") if k in spec})
    if name=="hybrid3d":
        return Hybrid3D(w,tuple(spec["patch"]),**{k:spec[k] for k in ("normalization","dropout","heads","transformer_layers","transformer_dropout") if k in spec})
    if name=="unetr":
        from monai.networks.nets import UNETR
        params=dict(in_channels=1,out_channels=1,img_size=tuple(spec["patch"]),
                    feature_size=8,hidden_size=192,mlp_dim=384,num_heads=6,
                    norm_name=("group",{"num_groups":4}))
        params.update(spec.get("model_kwargs",{}))
        return UNETR(**params)
    if name=="swin_unetr":
        from monai.networks.nets import SwinUNETR
        import inspect
        params=dict(in_channels=1,out_channels=1,feature_size=12,depths=(1,1,1,1),
                    num_heads=(3,6,12,24),window_size=4,use_checkpoint=True,
                    norm_name=("group",{"num_groups":4}))
        params.update(spec.get("model_kwargs",{}))
        if "img_size" in inspect.signature(SwinUNETR).parameters:
            params["img_size"]=tuple(spec["patch"])
        return SwinUNETR(**params)
    raise ValueError(f"Unknown model: {name}")

def final_logits(output):
    return output[-1] if isinstance(output,(list,tuple)) else output

def model_cost(model,shape):
    """Conv/linear MAC proxy; excludes interpolation, normalisation and attention products."""
    count=0
    def hook(module,inputs,output):
        nonlocal count
        if isinstance(module,(nn.Conv2d,nn.Conv3d)):
            count+=output.numel()*math.prod(module.kernel_size)*module.in_channels//module.groups
        elif isinstance(module,nn.Linear):
            count+=output.numel()*module.in_features
    handles=[m.register_forward_hook(hook) for m in model.modules() if isinstance(m,(nn.Conv2d,nn.Conv3d,nn.Linear))]
    try:
        model.eval()
        with torch.no_grad():
            out=final_logits(model(torch.zeros(shape)))
        if out.shape!=(shape[0],1,*shape[2:]):
            raise ValueError(f"Invalid logit grid: {out.shape}")
    finally:
        for h in handles: h.remove()
    return int(count),sum(p.numel() for p in model.parameters())

