# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Compact frame encoders, recurrent, convolutional and attention video models."""

import torch
from torch import nn

from temporal_config import FRAMES, MODELS

# ====================== 01. Shared Frame Representation ======================
class FrameEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        layers=[]
        previous=1
        for width in (16,32,64):
            layers.extend([nn.Conv2d(previous,width,3,stride=2,padding=1),
                           nn.GroupNorm(4,width),nn.ReLU()])
            previous=width
        self.net=nn.Sequential(*layers,nn.AdaptiveAvgPool2d(1),nn.Flatten())
    def forward(self,x):
        return self.net(x)

# ========================= 02. Temporal Aggregation ==========================
class CineRegressor(nn.Module):
    def __init__(self,name):
        super().__init__()
        if name not in MODELS[1:] or name=="cnn_3d":
            raise ValueError(name)
        self.name=name
        self.encoder=FrameEncoder()
        if name=="cnn_gru":
            self.temporal=nn.GRU(64,64,batch_first=True)
        elif name=="cnn_lstm":
            self.temporal=nn.LSTM(64,64,batch_first=True)
        elif name=="cnn_tcn":
            self.temporal=nn.Sequential(
                nn.Conv1d(64,64,3,padding=1),nn.ReLU(),
                nn.Conv1d(64,64,3,padding=2,dilation=2),nn.ReLU())
        elif name=="cnn_attention":
            self.position=nn.Parameter(torch.zeros(1,FRAMES,64))
            layer=nn.TransformerEncoderLayer(64,4,128,dropout=0.,
                                             batch_first=True,norm_first=True)
            self.temporal=nn.TransformerEncoder(layer,2)
        self.head=nn.Linear(64,1)

    def forward(self,x):
        if self.name=="single_frame":
            features=self.encoder(x[:,x.shape[1]//2])
        else:
            b,t,c,h,w=x.shape
            sequence=self.encoder(x.reshape(b*t,c,h,w)).reshape(b,t,64)
            if self.name=="mean_pool":
                features=sequence.mean(1)
            elif self.name in ("cnn_gru","cnn_lstm"):
                features=self.temporal(sequence)[0][:,-1]
            elif self.name=="cnn_tcn":
                features=self.temporal(sequence.transpose(1,2)).mean(2)
            else:
                features=self.temporal(sequence+self.position).mean(1)
        return torch.sigmoid(self.head(features)).squeeze(-1)

class VideoCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(
            nn.Conv3d(1,8,3,stride=(1,2,2),padding=1),nn.GroupNorm(4,8),nn.ReLU(),
            nn.Conv3d(8,16,3,stride=2,padding=1),nn.GroupNorm(4,16),nn.ReLU(),
            nn.Conv3d(16,32,3,stride=2,padding=1),nn.GroupNorm(4,32),nn.ReLU(),
            nn.AdaptiveAvgPool3d(1),nn.Flatten(),nn.Linear(32,1))
    def forward(self,x):
        return torch.sigmoid(self.net(x.transpose(1,2))).squeeze(-1)

def build_model(name):
    return VideoCNN() if name=="cnn_3d" else CineRegressor(name)
