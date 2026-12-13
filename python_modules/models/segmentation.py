# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Portable PyTorch dense segmentation architectures; no study or data dependencies."""

import math
import torch
from torch import nn
from torch.nn import functional as F

# =========== 01. Convolutional blocks and encoder decoder networks ===========
def conv_type(dim):
    if dim not in (2, 3):
        raise ValueError("Segmentation supports two or three spatial dimensions.")
    return nn.Conv2d if dim == 2 else nn.Conv3d

class DoubleConv(nn.Module):
    """Two spatial convolutions with optional residual and channel recalibration."""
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
    """Configurable 2D/3D U-Net family with dense output logits.

    Parameters
    ----------
    cin, cout : int
        Input and output channels. Use three input channels for a 2.5D
        neighbouring-slice stack; the output still represents one 2D target.
    width : int, default=16
        Base channel count, doubled at each level if channels is omitted.
    dim : {2, 3}
        Spatial dimensionality. Input shape (N,C,H,W) or (N,C,D,H,W),
        where N is batch size, C channels, D depth, H height and W width.
    residual, attention, se, aspp, skip : bool
        Residual blocks, gated skips, squeeze/excitation, multi-rate context
        and encoder-to-decoder concatenation. Attention and ASPP here are 2D.
    depth : int, default=4
        Number of encoder levels. At least two; three pooling operations
        for depth four.
    channels : sequence of int or None
        Explicit channel count at each level, replacing width and depth.
    normalization : str or sequence of str
        "group", "batch" or "none". A list sets the corresponding encoder
        and decoder level independently of other levels.
    dropout : float or sequence of float
        Spatial dropout probabilities in [0,1); zero disables dropout.
        A sequence assigns each resolution level its own probability.

    Returns
    -------
    torch.Tensor
        Raw logits (N,cout,H,W) or (N,cout,D,H,W). Input and output spatial
        grids align; activation and thresholding belong to the objective
        and inference protocol, not to this model.

    Examples
    --------
    UNet(cin=1, cout=1, dim=2, width=12)
    UNet(cin=1, cout=1, dim=3, channels=[8,16,32,64],
         dropout=[0.,0.,0.1,0.2])
    """
    def __init__(self,cin=1,width=16,dim=2,residual=False,attention=False,se=False,aspp=False,skip=True,cout=1,depth=4,channels=None,normalization="group",dropout=0.):
        super().__init__()
        conv_type(dim)
        if min(cin, cout) < 1 or dim == 3 and (attention or aspp):
            raise ValueError("Invalid channels or unsupported 3D attention/ASPP.")
        self.dim,self.use_skip=dim,skip
        channels=list(channels) if channels is not None else [width*2**i for i in range(depth)]
        if len(channels)<2 or any(type(c) is not int or c<1 for c in channels):
            raise ValueError("Invalid encoder channels")

        def level_values(value):
            values = list(value) if isinstance(value, (list, tuple)) else [value] * len(channels)
            if len(values) != len(channels):
                raise ValueError("One setting per encoder resolution level is required.")
            return values

        norms, drops = level_values(normalization), level_values(dropout)
        self.enc=nn.ModuleList([DoubleConv(a,b,dim,residual,se,norms[i],drops[i])
                                for i,(a,b) in enumerate(zip([cin]+channels[:-1],channels))])
        self.pool=nn.MaxPool2d(2) if dim==2 else nn.MaxPool3d(2)
        self.context=ASPP(channels[-1]) if aspp else nn.Identity()
        self.gates=nn.ModuleList([AttentionGate(a,b) for a,b in zip(channels[-2::-1],channels[:0:-1])]) if attention else None
        self.dec=nn.ModuleList([DoubleConv(b+(a if skip else 0),a,dim,residual,se,norms[i],drops[i])
                                for i,(a,b) in zip(range(len(channels)-2,-1,-1),
                                                   zip(channels[-2::-1],channels[:0:-1]))])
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
    """Configurable U-Net++ teaching adaptation with dense skip pathways.

    Input (N,1,H,W); N is batch size, H/W spatial axes. Width is the base
    channel count and depth the number of levels. With deep=True, training
    returns a tuple of full-grid logits; evaluation returns the last head.
    """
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
    """Compact CNN-token self-attention bridge and spatial skip decoder.

    Input (N,1,D,H,W), with fixed spatial patch (D,H,W). Width determines
    the token width (4*width); heads must divide it. Transformer layers and
    dropout control the attention bridge. Returns full-grid binary logits.
    """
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
