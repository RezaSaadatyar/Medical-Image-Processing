# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Portable 3D pullback registration and differentiable field operations."""

from math import gcd

import torch
from torch import nn
from torch.nn import functional as F

# =================== 01. Differentiable Pullback Sampling ====================
def torch_warp(moving, field, padding_mode="zeros"):
    """Sample B,C,D,H,W tensors with B,3,D,H,W voxel offsets in z,y,x order."""
    if (moving.ndim != 5 or field.ndim != 5 or field.shape[1] != 3
            or moving.shape[0] != field.shape[0] or moving.shape[2:] != field.shape[2:]
            or min(moving.shape[2:]) < 2):
        raise ValueError("Expected compatible B,C,D,H,W and B,3,D,H,W tensors.")
    depth, height, width = moving.shape[2:]
    axes = [torch.arange(size, device=moving.device, dtype=moving.dtype)
            for size in (depth, height, width)]
    coordinates = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=0)[None] + field
    grid = torch.stack((2 * coordinates[:, 2] / (width - 1) - 1,
                        2 * coordinates[:, 1] / (height - 1) - 1,
                        2 * coordinates[:, 0] / (depth - 1) - 1), dim=-1)
    return F.grid_sample(moving, grid, mode="bilinear", padding_mode=padding_mode,
                         align_corners=True)


def compose_fields_torch(outer, inner):
    """Return the voxel displacement of the outer map after the inner map."""
    return inner + torch_warp(outer, inner, padding_mode="border")


def integrate_velocity_torch(velocity, steps=5):
    """Approximate the exponential of a voxel velocity by scaling and squaring."""
    field = velocity / (2 ** steps)
    for _ in range(steps):
        field = compose_fields_torch(field, field)
    return field


# ================== 02. Compact Shared Encoder and Decoder ===================
def conv_block(cin, cout, normalization="group", dropout=0., activation_slope=.2):
    """Make two same-resolution convolutions with separate normalisations."""
    def norm():
        if normalization == "group":
            return nn.GroupNorm(gcd(4, cout), cout)
        if normalization == "batch":
            return nn.BatchNorm3d(cout)
        if normalization == "none":
            return nn.Identity()
        raise ValueError("Unknown normalization.")

    if not 0 <= dropout < 1:
        raise ValueError("Invalid dropout.")
    layers = [
        nn.Conv3d(cin, cout, 3, padding=1), norm(), nn.LeakyReLU(activation_slope),
        nn.Conv3d(cout, cout, 3, padding=1), norm(), nn.LeakyReLU(activation_slope),
    ]
    if dropout:
        layers.append(nn.Dropout3d(dropout))
    return nn.Sequential(*layers)


class DenseRegistration(nn.Module):
    """3D encoder/decoder with optional attention or stationary velocity.

    Fixed and moving inputs have shape (N, 1, D, H, W), where N is the
    number of pairs and D, H and W are the shared spatial dimensions.
    The output (N, 3, D, H, W) stores dz, dy and dx pullback displacements in
    voxels. The output head begins at zero. The bounded raw prediction is
    integrated only in stationary-velocity mode.

    Channels gives the convolution widths from shallow to deep. Each encoder
    level after the first uses factor-two average pooling. The attention path
    pools the bottleneck onto a cubic token grid before applying the encoder.
    Its feature width must be divisible by the number of attention heads.
    """

    def __init__(self, attention=False, stationary_velocity=False, channels=(8, 16, 32),
                 normalization="group", dropout=0., activation_slope=.2,
                 attention_heads=4, attention_layers=2, attention_dropout=0.,
                 token_grid=4, max_displacement=12.0, integration_steps=5):
        super().__init__()
        channels = list(channels)
        if (len(channels) < 2 or min(channels) < 1 or max_displacement <= 0
                or integration_steps < 0 or token_grid < 1):
            raise ValueError("Invalid registration architecture.")
        self.attention = attention
        self.stationary_velocity = stationary_velocity
        self.max_displacement = max_displacement
        self.integration_steps = integration_steps
        self.token_grid = token_grid
        self.configuration = dict(
            channels=channels, normalization=normalization, dropout=dropout,
            activation_slope=activation_slope, attention_heads=attention_heads,
            attention_layers=attention_layers, attention_dropout=attention_dropout,
            token_grid=token_grid, max_displacement=max_displacement,
            integration_steps=integration_steps,
        )
        blocks = dict(normalization=normalization, dropout=dropout,
                      activation_slope=activation_slope)
        self.enc = nn.ModuleList([conv_block(a, b, **blocks)
                                  for a, b in zip([2] + channels[:-1], channels, strict=True)])
        self.pool = nn.AvgPool3d(2)
        width = channels[-1]
        if attention:
            self.position = nn.Parameter(torch.zeros(1, token_grid ** 3, width))
            layer = nn.TransformerEncoderLayer(
                d_model=width, nhead=attention_heads, dim_feedforward=2 * width,
                dropout=attention_dropout, batch_first=True, norm_first=True,
            )
            self.transformer = nn.TransformerEncoder(
                layer, num_layers=attention_layers, enable_nested_tensor=False,
            )
        self.dec = nn.ModuleList([conv_block(a + b, b, **blocks)
                                  for a, b in zip(channels[:0:-1], channels[-2::-1], strict=True)])
        self.flow = nn.Conv3d(channels[0], 3, 3, padding=1)
        nn.init.zeros_(self.flow.weight)
        nn.init.zeros_(self.flow.bias)

    def predict_parameters(self, fixed, moving):
        """Return raw direct displacements or a stationary voxel velocity."""
        x = torch.cat((fixed, moving), dim=1)
        levels = []
        for index, block in enumerate(self.enc):
            x = block(x if index == 0 else self.pool(x))
            levels.append(x)
        if self.attention:
            pooled = F.adaptive_avg_pool3d(x, (self.token_grid,) * 3)
            tokens = self.transformer(pooled.flatten(2).transpose(1, 2) + self.position)
            context = tokens.transpose(1, 2).reshape(pooled.shape)
            x = x + F.interpolate(context, size=x.shape[2:], mode="trilinear", align_corners=True)
        for block, skip in zip(self.dec, levels[-2::-1], strict=True):
            x = F.interpolate(x, size=skip.shape[2:], mode="trilinear", align_corners=True)
            x = block(torch.cat((x, skip), dim=1))
        return self.max_displacement * torch.tanh(self.flow(x))

    def forward(self, fixed, moving):
        raw = self.predict_parameters(fixed, moving)
        return integrate_velocity_torch(raw, self.integration_steps) if self.stationary_velocity else raw
