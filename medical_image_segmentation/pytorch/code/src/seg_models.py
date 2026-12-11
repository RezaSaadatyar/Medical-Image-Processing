# ==================== Presented by: Reza Saadatyar (2026) ====================
"""PyTorch segmentation architectures with logits on the input target grid."""

import math
import torch
from torch import nn
from torch.nn import functional as F

# =========== 01. Convolutional blocks and encoder decoder networks ===========
def conv_type(dim):
    return nn.Conv2d if dim==2 else nn.Conv3d

class DoubleConv(nn.Module):
    def __init__(self, cin, cout, dim=2, residual=False, se=False, normalization="group", dropout=0.):
        super().__init__()
        conv=conv_type(dim)
        def norm():
            if normalization=="group": return nn.GroupNorm(math.gcd(4,cout),cout)
            if normalization=="batch": return (nn.BatchNorm2d if dim==2 else nn.BatchNorm3d)(cout)
            if normalization=="none": return nn.Identity()
            raise ValueError("Unknown normalization")
        if not 0<=dropout<1: raise ValueError("dropout must be in [0,1)")
        layers=[conv(cin,cout,3,padding=1),norm(),nn.ReLU(),conv(cout,cout,3,padding=1),norm()]
        if dropout: layers.append((nn.Dropout2d if dim==2 else nn.Dropout3d)(dropout))
        self.body=nn.Sequential(*layers)
        self.skip=(conv(cin,cout,1) if cin!=cout else nn.Identity()) if residual else None
        self.se=nn.Sequential(nn.Linear(cout,max(1,cout//4)),nn.ReLU(),
                              nn.Linear(max(1,cout//4),cout),nn.Sigmoid()) if se else None

    def forward(self,x):
        y=self.body(x)
        if self.se is not None:
            gate=self.se(y.mean(tuple(range(2,y.ndim))))
            y=y*gate.reshape(gate.shape+(1,)*(y.ndim-2))
        return F.relu(y if self.skip is None else y+self.skip(x))

def resize_like(x,y):
    return F.interpolate(x,size=y.shape[2:],mode="bilinear" if x.ndim==4 else "trilinear",align_corners=False)

class AttentionGate(nn.Module):
    def __init__(self,channels,gating):
        super().__init__()
        inner=max(1,channels//2)
        self.theta=nn.Conv2d(channels,inner,1)
        self.phi=nn.Conv2d(gating,inner,1)
        self.psi=nn.Conv2d(inner,1,1)

    def forward(self,x,g):
        return x*torch.sigmoid(self.psi(F.relu(self.theta(x)+self.phi(resize_like(g,x)))))

class ASPP(nn.Module):
    """Compact multi-rate context block, not an exact published configuration."""
    def __init__(self,c):
        super().__init__()
        self.branches=nn.ModuleList([nn.Conv2d(c,c,3,padding=r,dilation=r) for r in (1,2,4)])
        self.mix=nn.Conv2d(3*c,c,1)

    def forward(self,x):
        return self.mix(torch.cat([F.relu(b(x)) for b in self.branches],dim=1))

class UNet(nn.Module):
    def __init__(self,cin=1,width=16,dim=2,residual=False,attention=False,se=False,aspp=False,skip=True,cout=1,depth=4,channels=None,normalization="group",dropout=0.):
        super().__init__()
        self.dim,self.use_skip=dim,skip
        channels=list(channels) if channels is not None else [width*2**i for i in range(depth)]
        if len(channels)<2 or any(c<1 for c in channels): raise ValueError("Invalid encoder channels")
        self.enc=nn.ModuleList([DoubleConv(a,b,dim,residual,se,normalization,dropout) for a,b in zip([cin]+channels[:-1],channels)])
        self.pool=nn.MaxPool2d(2) if dim==2 else nn.MaxPool3d(2)
        self.context=ASPP(channels[-1]) if aspp else nn.Identity()
        self.gates=nn.ModuleList([AttentionGate(a,b) for a,b in zip(channels[-2::-1],channels[:0:-1])]) if attention else None
        self.dec=nn.ModuleList([DoubleConv(b+(a if skip else 0),a,dim,residual,se,normalization,dropout)
                                for a,b in zip(channels[-2::-1],channels[:0:-1])])
        self.out=conv_type(dim)(channels[0],cout,1)

    def forward(self,x):
        levels=[]
        for i,block in enumerate(self.enc):
            x=block(x if i==0 else self.pool(x))
            levels.append(x)
        x=self.context(x)
        for i,(block,s) in enumerate(zip(self.dec,levels[-2::-1])):
            if self.gates is not None:
                s=self.gates[i](s,x)
            x=resize_like(x,s)
            x=block(torch.cat([x,s],dim=1) if self.use_skip else x)
        return self.out(x)

class FCN(nn.Module):
    """Small fully convolutional coarse-logit baseline with no skip features."""
    def __init__(self,width=16,cout=1,depth=3,normalization="group",dropout=0.):
        super().__init__()
        if depth<1: raise ValueError("FCN depth must be positive.")
        layers=[]
        for i in range(depth):
            if i: layers.append(nn.MaxPool2d(2))
            layers.append(DoubleConv(1 if i==0 else width*2**(i-1),width*2**i,
                                     normalization=normalization,dropout=dropout))
        self.body=nn.Sequential(*layers,nn.Conv2d(width*2**(depth-1),cout,1))
    def forward(self,x):
        return resize_like(self.body(x),x)

class NestedUNet(nn.Module):
    """Three-level U-Net++ teaching adaptation with dense skip pathways."""
    def __init__(self,width=16,deep=True,depth=4,normalization="group",dropout=0.):
        super().__init__()
        self.deep=deep
        if depth<2: raise ValueError("Nested U-Net depth must be at least 2.")
        self.depth=depth
        ch=[width*2**i for i in range(depth)]
        self.pool=nn.MaxPool2d(2)
        self.blocks=nn.ModuleDict()
        for i in range(self.depth):
            self.blocks[f"{i}_0"]=DoubleConv(1 if i==0 else ch[i-1],ch[i],normalization=normalization,dropout=dropout)
        for j in range(1,self.depth):
            for i in range(self.depth-j):
                self.blocks[f"{i}_{j}"]=DoubleConv(j*ch[i]+ch[i+1],ch[i],normalization=normalization,dropout=dropout)
        self.out=nn.ModuleList([nn.Conv2d(width,1,1) for _ in range(self.depth-1)])

    def forward(self,x):
        nodes={}
        for i in range(self.depth):
            nodes[i,0]=self.blocks[f"{i}_0"](x if i==0 else self.pool(nodes[i-1,0]))
        for j in range(1,self.depth):
            for i in range(self.depth-j):
                prior=[nodes[i,k] for k in range(j)]
                nodes[i,j]=self.blocks[f"{i}_{j}"](torch.cat(prior+[resize_like(nodes[i+1,j-1],prior[0])],dim=1))
        outputs=[h(nodes[0,j]) for j,h in enumerate(self.out,1)]
        return tuple(outputs) if self.deep and self.training else outputs[-1]

# ================== 02. Spatial attention and model factory ==================
class Hybrid3D(nn.Module):
    """Compact CNN-token self-attention bridge and spatial skip decoder."""
    def __init__(self,width=12,patch=(32,64,64),normalization="group",dropout=0.,heads=4,transformer_layers=2,transformer_dropout=.1):
        super().__init__()
        self.first=DoubleConv(1,width,3,normalization=normalization,dropout=dropout)
        self.down=nn.Conv3d(width,2*width,4,stride=4)
        self.down2=nn.Conv3d(2*width,4*width,2,stride=2)
        n=math.prod(p//8 for p in patch)
        self.pos=nn.Parameter(torch.zeros(1,n,4*width))
        layer=nn.TransformerEncoderLayer(4*width,heads,8*width,batch_first=True,norm_first=True,dropout=transformer_dropout)
        self.encoder=nn.TransformerEncoder(layer,transformer_layers)
        self.decode=DoubleConv(5*width,width,3,normalization=normalization,dropout=dropout)
        self.out=nn.Conv3d(width,1,1)
    def forward(self,x):
        s=self.first(x)
        b=self.down2(F.relu(self.down(s)))
        token=b.flatten(2).transpose(1,2)
        if token.shape[1]!=self.pos.shape[1]:
            raise ValueError("Hybrid model requires the declared patch shape.")
        z=self.encoder(token+self.pos).transpose(1,2).reshape(b.shape)
        return self.out(self.decode(torch.cat([resize_like(z,s),s],dim=1)))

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

