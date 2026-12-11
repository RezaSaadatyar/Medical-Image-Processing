# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Reusable configurable spatial encoders and temporal aggregation."""
from math import gcd
import torch
from torch import nn
from temporal_config import FRAMES, MODELS

def norm_layer(width,dim,normalization):
    if normalization=="group":return nn.GroupNorm(gcd(4,width),width)
    if normalization=="batch":return (nn.BatchNorm2d if dim==2 else nn.BatchNorm3d)(width)
    if normalization=="none":return nn.Identity()
    raise ValueError("Unknown normalization.")

class FrameEncoder(nn.Module):
    def __init__(self,channels=(16,32,64),normalization="group",dropout=0.):
        super().__init__()
        if not channels or min(channels)<1 or not 0<=dropout<1:raise ValueError("Invalid encoder configuration.")
        layers=[];previous=1
        for width in channels:
            layers.extend([nn.Conv2d(previous,width,3,stride=2,padding=1),norm_layer(width,2,normalization),nn.ReLU()])
            if dropout:layers.append(nn.Dropout2d(dropout))
            previous=width
        self.width=previous
        self.net=nn.Sequential(*layers,nn.AdaptiveAvgPool2d(1),nn.Flatten())
    def forward(self,x):return self.net(x)

class CineRegressor(nn.Module):
    def __init__(self,name,channels=(16,32,64),normalization="group",dropout=0.,
                 recurrent_layers=1,attention_heads=4,attention_layers=2,attention_dropout=0.,
                 dilations=(1,2)):
        super().__init__()
        if name not in MODELS[1:] or name=="cnn_3d":raise ValueError(name)
        self.name=name;self.encoder=FrameEncoder(channels,normalization,dropout);w=self.encoder.width
        if name in ("cnn_gru","cnn_lstm"):
            cls=nn.GRU if name=="cnn_gru" else nn.LSTM
            self.temporal=cls(w,w,num_layers=recurrent_layers,batch_first=True,dropout=dropout if recurrent_layers>1 else 0.)
        elif name=="cnn_tcn":
            self.temporal=nn.Sequential(*[layer for d in dilations for layer in (nn.Conv1d(w,w,3,padding=d,dilation=d),nn.ReLU())])
        elif name=="cnn_attention":
            self.position=nn.Parameter(torch.zeros(1,FRAMES,w))
            layer=nn.TransformerEncoderLayer(w,attention_heads,2*w,dropout=attention_dropout,batch_first=True,norm_first=True)
            self.temporal=nn.TransformerEncoder(layer,attention_layers)
        self.head=nn.Linear(w,1)
    def forward(self,x):
        if self.name=="single_frame":features=self.encoder(x[:,x.shape[1]//2])
        else:
            b,t,c,h,w=x.shape
            sequence=self.encoder(x.reshape(b*t,c,h,w)).reshape(b,t,self.encoder.width)
            if self.name=="mean_pool":features=sequence.mean(1)
            elif self.name in ("cnn_gru","cnn_lstm"):features=self.temporal(sequence)[0][:,-1]
            elif self.name=="cnn_tcn":features=self.temporal(sequence.transpose(1,2)).mean(2)
            else:features=self.temporal(sequence+self.position).mean(1)
        return torch.sigmoid(self.head(features)).squeeze(-1)

class VideoCNN(nn.Module):
    def __init__(self,channels=(8,16,32),normalization="group",dropout=0.):
        super().__init__()
        if not channels or min(channels)<1 or not 0<=dropout<1:raise ValueError("Invalid 3D channels/dropout.")
        layers=[];previous=1
        for i,width in enumerate(channels):
            layers.extend([nn.Conv3d(previous,width,3,stride=(1,2,2) if i==0 else 2,padding=1),norm_layer(width,3,normalization),nn.ReLU()])
            if dropout:layers.append(nn.Dropout3d(dropout))
            previous=width
        self.net=nn.Sequential(*layers,nn.AdaptiveAvgPool3d(1),nn.Flatten(),nn.Linear(previous,1))
    def forward(self,x):return torch.sigmoid(self.net(x.transpose(1,2))).squeeze(-1)

def build_model(name,**kwargs):return VideoCNN(**kwargs) if name=="cnn_3d" else CineRegressor(name,**kwargs)
