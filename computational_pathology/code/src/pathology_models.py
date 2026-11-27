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
    def __init__(self):
        super().__init__()
        layers=[]
        cin=3
        for width in (16,32,64):
            layers.extend([nn.Conv2d(cin,width,3,stride=2,padding=1),
                           nn.GroupNorm(4,width),nn.ReLU()])
            cin=width
        self.net=nn.Sequential(*layers,nn.AdaptiveAvgPool2d(1),
                               nn.Flatten(),nn.Linear(64,1))

    def forward(self,x):
        return self.net(x).squeeze(-1)

# ============= 02. Bag Models with Shared Feature Representation =============
class BagModel(nn.Module):
    """All candidates receive the same fixed 512-D embeddings."""
    def __init__(self,name):
        super().__init__()
        if name not in BAG_MODELS:
            raise ValueError(name)
        self.name=name
        self.embed=nn.Sequential(nn.Linear(512,64),nn.LayerNorm(64),nn.ReLU())
        if name=="gated_mil":
            self.v=nn.Linear(64,32)
            self.u=nn.Linear(64,32)
            self.w=nn.Linear(32,1)
        if name=="attention_mil":
            layer=nn.TransformerEncoderLayer(64,4,128,dropout=0.,
                                             batch_first=True,norm_first=True)
            self.encoder=nn.TransformerEncoder(layer,2)
        self.head=nn.Linear(64,1)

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
