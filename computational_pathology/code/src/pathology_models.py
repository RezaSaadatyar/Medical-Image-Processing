# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Frozen transfer representations, a compact CNN and set-based MIL."""

import numpy as np
import torch
from torch import nn
from torchvision.models import resnet18,ResNet18_Weights

from pathology_config import BAG_MODELS

# ============================ 01. Patch Encoders =============================
def frozen_encoder(device):
    weights=ResNet18_Weights.IMAGENET1K_V1
    model=resnet18(weights=weights)
    model.fc=nn.Identity()
    model.requires_grad_(False)
    return model.to(device).eval()

def encoder_input(images,device):
    x=torch.from_numpy(np.ascontiguousarray(images)).permute(0,3,1,2).float().to(device)/255.
    # The fixed ImageNet statistics accompany the pretrained weights.
    mean=x.new_tensor([.485,.456,.406])[None,:,None,None]
    std=x.new_tensor([.229,.224,.225])[None,:,None,None]
    return (x-mean)/std

class PatchCNN(nn.Module):
    def __init__(self,widths=(16,32,64),normalization="group",dropout=0.):
        super().__init__()
        if not widths or min(widths)<1 or not 0<=dropout<1 or normalization not in ("group","batch","none"):raise ValueError("Invalid patch architecture")
        from math import gcd
        layers=[]
        cin=3
        for width in widths:
            layers.append(nn.Conv2d(cin,width,3,stride=2,padding=1))
            if normalization=="group":layers.append(nn.GroupNorm(gcd(4,width),width))
            if normalization=="batch":layers.append(nn.BatchNorm2d(width))
            layers.append(nn.ReLU())
            if dropout:layers.append(nn.Dropout2d(dropout))
            cin=width
        self.net=nn.Sequential(*layers,nn.AdaptiveAvgPool2d(1),
                               nn.Flatten(),nn.Linear(cin,1))

    def forward(self,x):
        return self.net(x).squeeze(-1)

# ============= 02. Bag Models with Shared Feature Representation =============
class BagModel(nn.Module):
    """All candidates receive the same fixed 512-D embeddings."""
    def __init__(self,name,width=64,attention_width=32,heads=4,depth=2,dropout=0.):
        super().__init__()
        if name not in BAG_MODELS:
            raise ValueError(name)
        self.name=name
        if min(width,attention_width,heads,depth)<1 or not 0<=dropout<1 or (name=="attention_mil" and width%heads):raise ValueError("Invalid bag architecture")
        self.embed=nn.Sequential(nn.Linear(512,width),nn.LayerNorm(width),nn.ReLU(),nn.Dropout(dropout))
        if name=="gated_mil":
            self.v=nn.Linear(width,attention_width)
            self.u=nn.Linear(width,attention_width)
            self.w=nn.Linear(attention_width,1)
        if name=="attention_mil":
            layer=nn.TransformerEncoderLayer(width,heads,width*2,dropout=dropout,
                                             batch_first=True,norm_first=True)
            self.encoder=nn.TransformerEncoder(layer,depth)
        self.head=nn.Linear(width,1)

    def forward(self,x,return_weights=False):
        z=self.embed(x)
        weights=None
        if self.name=="mean_mil":
            pooled=z.mean(1)
        elif self.name=="max_mil":
            pooled=z.max(1).values
        elif self.name=="gated_mil":
            weights=torch.softmax(self.w(torch.tanh(self.v(z))*
                                          torch.sigmoid(self.u(z))).squeeze(-1),dim=1)
            pooled=(weights.unsqueeze(-1)*z).sum(1)
        else:
            # No positional embeddings: this is a set model, not spatial WSI attention.
            pooled=self.encoder(z).mean(1)
        logits=self.head(pooled).squeeze(-1)
        return (logits,weights) if return_weights else logits

