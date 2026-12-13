# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Portable spatial regression architectures, independent of data and training."""

import torch
from torch import nn


def _layer_values(value, count):
    values = list(value) if isinstance(value, (tuple, list)) else [value]*count
    if len(values) != count:
        raise ValueError("One setting per convolutional layer is required.")
    return values


class HeatmapNet(nn.Module):
    """Same-resolution heatmap network for independent 2D or 3D localisation.

    ndim: spatial dimensions (2 or 3); outputs: number of output heatmaps.
    channels: output widths of successive convolutional layers.
    normalization: none, batch or group; dropout: spatial channel-drop rate.
    Both accept a scalar or one value per convolutional layer.
    input_channels selects the channel count C (default 1).
    Inputs are (N,C,H,W) or (N,C,D,H,W); N batch size, D depth,
    H height and W width. Outputs are raw logits on the same spatial grid.
    No pooling or classification head is used.
    """
    def __init__(self, ndim=2, outputs=2, channels=(8,12,12), normalization="none", dropout=0., input_channels=1):
        super().__init__()
        conv = nn.Conv2d if ndim == 2 else nn.Conv3d
        if ndim not in (2, 3):
            raise ValueError("Use 2D or 3D convolutions.")
        if not channels or min(channels)<1 or min(input_channels, outputs)<1: raise ValueError("Invalid channels/dropout.")
        self.configuration=dict(ndim=ndim,outputs=outputs,channels=list(channels),normalization=normalization,dropout=dropout,input_channels=input_channels)
        layers=[]; cin=input_channels
        for cout, norm, drop in zip(channels, _layer_values(normalization,len(channels)), _layer_values(dropout,len(channels))):
            if not 0 <= drop < 1: raise ValueError('Invalid dropout.')
            layers.append(conv(cin,cout,3,padding=1))
            if norm=="batch": layers.append((nn.BatchNorm2d if ndim==2 else nn.BatchNorm3d)(cout))
            elif norm=="group": layers.append(nn.GroupNorm(1,cout))
            elif norm!="none": raise ValueError("Unknown normalization.")
            layers.append(nn.ReLU())
            if drop: layers.append((nn.Dropout2d if ndim==2 else nn.Dropout3d)(drop))
            cin=cout
        self.net=nn.Sequential(*layers,conv(cin,outputs,1))

    def forward(self, x):
        return self.net(x)


class CoordinateNet(nn.Module):
    """Direct normalised xy regression retaining coarse spatial features.

    landmarks: number of ordered points; channels: convolutional widths;
    hidden: dense hidden width; pool: adaptive pooling grid side length.
    normalization/dropout: scalar or per-convolutional-layer choices.
    Input (N,C,H,W) uses input_channels=C (default 1); N batch size,
    H height, W width. Output (N,landmarks,2) contains sigmoid-normalised
    x and y coordinates. Convert to pixel units using (W-1,H-1).
    """
    def __init__(self, landmarks=2, channels=(8,16), hidden=64, pool=6,
                 normalization="none", dropout=0., input_channels=1):
        super().__init__()
        self.landmarks = landmarks
        if not channels or min(channels)<1 or min(input_channels, landmarks, hidden, pool)<1: raise ValueError("Invalid architecture.")
        self.configuration=dict(landmarks=landmarks,channels=list(channels),hidden=hidden,pool=pool,normalization=normalization,dropout=dropout,input_channels=input_channels)
        layers=[];cin=input_channels
        for i,(cout,norm,drop) in enumerate(zip(channels,_layer_values(normalization,len(channels)),_layer_values(dropout,len(channels)))):
            if not 0 <= drop < 1: raise ValueError('Invalid dropout.')
            layers.append(nn.Conv2d(cin,cout,3,padding=1))
            if norm=="batch": layers.append(nn.BatchNorm2d(cout))
            elif norm=="group": layers.append(nn.GroupNorm(1,cout))
            elif norm!="none": raise ValueError("Unknown normalization.")
            layers.append(nn.ReLU())
            if drop: layers.append(nn.Dropout2d(drop))
            if i<len(channels)-1: layers.append(nn.MaxPool2d(2))
            cin=cout
        self.net=nn.Sequential(*layers,nn.AdaptiveAvgPool2d((pool,pool)),nn.Flatten(),
                               nn.Linear(cin*pool*pool,hidden),nn.ReLU(),
                               nn.Linear(hidden,landmarks*2),nn.Sigmoid())

    def forward(self, x):
        return self.net(x).reshape(-1, self.landmarks, 2)


