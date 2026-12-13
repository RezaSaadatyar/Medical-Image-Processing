# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Reusable vision models for temporally ordered medical images."""

from math import gcd

import torch
from torch import nn
from torch.nn import functional as F

# =========================== 01. Spatial Encoder ============================


def norm_layer(width, dim, normalization):
    """Create dimension-aware group, batch or identity normalisation."""

    if normalization == "group":
        return nn.GroupNorm(gcd(4, width), width)
    if normalization == "batch":
        return (nn.BatchNorm2d if dim == 2 else nn.BatchNorm3d)(width)
    if normalization == "none":
        return nn.Identity()
    raise ValueError("Unknown normalization.")


class FrameEncoder(nn.Module):
    """Encode single-channel image frames independently with strided convolutions."""

    def __init__(self, channels=(16, 32, 64), normalization="group", dropout=0.0):
        super().__init__()
        if not channels or min(channels) < 1 or (not 0 <= dropout < 1):
            raise ValueError("Invalid encoder configuration.")
        layers = []
        previous = 1
        for width in channels:
            layers.extend(
                [
                    nn.Conv2d(previous, width, 3, stride=2, padding=1),
                    norm_layer(width, 2, normalization),
                    nn.ReLU(),
                ]
            )
            if dropout:
                layers.append(nn.Dropout2d(dropout))
            previous = width
        self.width = previous
        self.net = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten())

    def forward(self, x):
        return self.net(x)


# ==================== 02. Masked Per-frame Phase Models =====================


class ConvLSTM(nn.Module):
    """Convolutional gated state [B,hidden,H,W] without future frames."""

    def __init__(self, hidden=16):
        super().__init__()
        self.hidden = hidden
        self.input = nn.Sequential(
            nn.Conv2d(1, hidden, 3, 2, 1),
            nn.ReLU(),
            nn.Conv2d(hidden, hidden, 3, 2, 1),
            nn.ReLU(),
        )
        self.gates = nn.Conv2d(2 * hidden, 4 * hidden, 3, padding=1)

    def forward(self, x, valid):
        b, t, c, h, w = x.shape
        z = self.input(x.reshape(b * t, c, h, w)).reshape(
            b, t, self.hidden, (h + 3) // 4, (w + 3) // 4
        )
        state = torch.zeros_like(z[:, 0])
        memory = torch.zeros_like(state)
        outputs = []
        for j in range(t):
            i, f, o, g = self.gates(torch.cat((z[:, j], state), 1)).chunk(4, 1)
            new_memory = f.sigmoid() * memory + i.sigmoid() * g.tanh()
            new_state = o.sigmoid() * new_memory.tanh()
            mask = valid[:, j, None, None, None]
            memory = torch.where(mask, new_memory, memory)
            state = torch.where(mask, new_state, state)
            outputs.append(state.mean((-1, -2)))
        return torch.stack(outputs, 1)


class TemporalConv(nn.Module):
    """Process masked frame features using causal or symmetric dilated convolutions."""

    def __init__(self, width=64, causal=True, dilations=(1, 2, 4)):
        super().__init__()
        self.dilations = tuple(dilations)
        self.layers = nn.ModuleList(
            [nn.Conv1d(width, width, 3, dilation=d) for d in self.dilations]
        )
        self.causal = causal

    def forward(self, x, valid):
        h = x.transpose(1, 2)
        for d, layer in zip(self.dilations, self.layers):
            pad = (2 * d, 0) if self.causal else (d, d)
            h = F.relu(layer(F.pad(h, pad)))
            h = h * valid[:, None, :]
        return h.transpose(1, 2)


class VideoPhaseModel(nn.Module):
    """Return logits and per-frame features; no frame aggregation in frame-only mode."""

    def __init__(
        self,
        kind,
        n_classes=3,
        causal=True,
        channels=(16, 32, 64),
        normalization="group",
        dropout=0.0,
        recurrent_layers=1,
        attention_heads=4,
        attention_layers=2,
        attention_dropout=0.0,
        convlstm_hidden=16,
        dilations=(1, 2, 4),
    ):
        super().__init__()
        self.kind, self.causal = (kind, causal)
        if (causal or kind == "frame") and normalization == "batch":
            raise ValueError(
                "Batch normalization across frames can leak future observations in training."
            )
        self.encoder = (
            FrameEncoder(channels, normalization, dropout) if kind != "convlstm" else None
        )
        width = self.encoder.width if self.encoder is not None else convlstm_hidden
        if kind in ("rnn", "gru", "lstm"):
            klass = {"rnn": nn.RNN, "gru": nn.GRU, "lstm": nn.LSTM}[kind]
            self.temporal = klass(
                width,
                width,
                batch_first=True,
                bidirectional=not causal,
                num_layers=recurrent_layers,
                dropout=dropout if recurrent_layers > 1 else 0.0,
            )
            width *= 1 if causal else 2
        elif kind == "convlstm":
            if not causal:
                raise ValueError("This ConvLSTM implementation is forward-only.")
            self.temporal = ConvLSTM(convlstm_hidden)
            width = convlstm_hidden
        elif kind == "tcn":
            self.temporal = TemporalConv(width=width, causal=causal, dilations=dilations)
        elif kind == "attention":
            layer = nn.TransformerEncoderLayer(
                width,
                attention_heads,
                2 * width,
                dropout=attention_dropout,
                batch_first=True,
                norm_first=True,
            )
            self.temporal = nn.TransformerEncoder(layer, attention_layers)
            self.time_projection = nn.Linear(2, width)
        elif kind != "frame":
            raise ValueError(kind)
        self.feature_width = width
        self.head = nn.Linear(width, n_classes)

    def forward(self, x, valid, times):
        if x.ndim != 5 or x.shape[:2] != valid.shape or times.shape != valid.shape:
            raise ValueError("Expected [B,T,C,H,W], [B,T] mask and times.")
        if not valid[:, 0].all() or (valid[:, 1:] & ~valid[:, :-1]).any():
            raise ValueError("Expected right padding only, no empty sequence.")
        b, t, c, h, w = x.shape
        if self.kind == "convlstm":
            z = self.temporal(x, valid)
        else:
            z = self.encoder(x.reshape(b * t, c, h, w)).reshape(b, t, self.encoder.width)
            z = z * valid.unsqueeze(-1)
            if self.kind in ("rnn", "gru", "lstm"):
                packed = nn.utils.rnn.pack_padded_sequence(
                    z, valid.sum(1).cpu(), batch_first=True, enforce_sorted=False
                )
                packed_out = self.temporal(packed)[0]
                z = nn.utils.rnn.pad_packed_sequence(
                    packed_out, batch_first=True, total_length=t
                )[0]
            elif self.kind == "tcn":
                z = self.temporal(z, valid)
            elif self.kind == "attention":
                seconds = torch.where(valid, times, torch.zeros_like(times))
                elapsed = (seconds - seconds[:, :1]).masked_fill(~valid, 0)
                delta = torch.cat(
                    [torch.zeros_like(elapsed[:, :1]), elapsed[:, 1:] - elapsed[:, :-1]], 1
                )
                delta = delta.masked_fill(~valid, 0)
                z = z + self.time_projection(torch.stack([elapsed, delta], -1))
                mask = (
                    torch.ones((t, t), dtype=torch.bool, device=x.device).triu(1)
                    if self.causal
                    else None
                )
                z = self.temporal(z, mask=mask, src_key_padding_mask=~valid)
        return (self.head(z), z)


# ======================= 03. Offline Cine Regression ========================


class CineRegressor(nn.Module):
    """Estimate an offline fraction in [0, 1] from a fixed-rate image clip."""

    def __init__(
        self,
        name,
        channels=(16, 32, 64),
        normalization="group",
        dropout=0.0,
        recurrent_layers=1,
        attention_heads=4,
        attention_layers=2,
        attention_dropout=0.0,
        dilations=(1, 2),
        frames=16,
    ):
        super().__init__()
        if name not in (
            "single_frame",
            "mean_pool",
            "cnn_gru",
            "cnn_lstm",
            "cnn_tcn",
            "cnn_attention",
        ):
            raise ValueError(name)
        self.name = name
        self.encoder = FrameEncoder(channels, normalization, dropout)
        w = self.encoder.width
        if name in ("cnn_gru", "cnn_lstm"):
            cls = nn.GRU if name == "cnn_gru" else nn.LSTM
            self.temporal = cls(
                w,
                w,
                num_layers=recurrent_layers,
                batch_first=True,
                dropout=dropout if recurrent_layers > 1 else 0.0,
            )
        elif name == "cnn_tcn":
            self.temporal = nn.Sequential(
                *[
                    layer
                    for d in dilations
                    for layer in (nn.Conv1d(w, w, 3, padding=d, dilation=d), nn.ReLU())
                ]
            )
        elif name == "cnn_attention":
            self.position = nn.Parameter(torch.zeros(1, frames, w))
            layer = nn.TransformerEncoderLayer(
                w,
                attention_heads,
                2 * w,
                dropout=attention_dropout,
                batch_first=True,
                norm_first=True,
            )
            self.temporal = nn.TransformerEncoder(layer, attention_layers)
        self.head = nn.Linear(w, 1)

    def forward(self, x):
        if self.name == "single_frame":
            features = self.encoder(x[:, x.shape[1] // 2])
        else:
            b, t, c, h, w = x.shape
            sequence = self.encoder(x.reshape(b * t, c, h, w)).reshape(b, t, self.encoder.width)
            if self.name == "mean_pool":
                features = sequence.mean(1)
            elif self.name in ("cnn_gru", "cnn_lstm"):
                features = self.temporal(sequence)[0][:, -1]
            elif self.name == "cnn_tcn":
                features = self.temporal(sequence.transpose(1, 2)).mean(2)
            else:
                if t != self.position.shape[1]:
                    raise ValueError("Cine length must match the configured attention input.")
                features = self.temporal(sequence + self.position).mean(1)
        return torch.sigmoid(self.head(features)).squeeze(-1)


class VideoCNN(nn.Module):
    """Estimate an offline fraction in [0, 1] with 3D spatiotemporal convolutions."""

    def __init__(self, channels=(8, 16, 32), normalization="group", dropout=0.0):
        super().__init__()
        if not channels or min(channels) < 1 or (not 0 <= dropout < 1):
            raise ValueError("Invalid 3D channels/dropout.")
        layers = []
        previous = 1
        for i, width in enumerate(channels):
            layers.extend(
                [
                    nn.Conv3d(previous, width, 3, stride=(1, 2, 2) if i == 0 else 2, padding=1),
                    norm_layer(width, 3, normalization),
                    nn.ReLU(),
                ]
            )
            if dropout:
                layers.append(nn.Dropout3d(dropout))
            previous = width
        self.net = nn.Sequential(
            *layers, nn.AdaptiveAvgPool3d(1), nn.Flatten(), nn.Linear(previous, 1)
        )

    def forward(self, x):
        return torch.sigmoid(self.net(x.transpose(1, 2))).squeeze(-1)


# =============== 04. Causal Video with Auxiliary Supervision ================


class GazePhaseModel(nn.Module):
    """Causal video model; auxiliary heatmaps are outputs, not inputs."""

    def __init__(
        self,
        n_classes=3,
        n_tools=1,
        channels=(16, 32),
        hidden=48,
        recurrent_layers=1,
        normalization="group",
        dropout=0.0,
    ):
        super().__init__()
        if normalization == "batch":
            raise ValueError("Batch normalization across frames can leak future observations.")
        layers = []
        previous = 1
        for width in channels:
            layers.extend(
                [
                    nn.Conv2d(previous, width, 3, 2, 1),
                    norm_layer(width, 2, normalization),
                    nn.ReLU(),
                ]
            )
            if dropout:
                layers.append(nn.Dropout2d(dropout))
            previous = width
        self.width = previous
        self.encoder = nn.Sequential(*layers)
        self.recurrent = nn.GRU(
            previous,
            hidden,
            batch_first=True,
            num_layers=recurrent_layers,
            dropout=dropout if recurrent_layers > 1 else 0.0,
        )
        self.phase = nn.Linear(hidden, n_classes)
        self.tool = nn.Linear(hidden, n_tools)
        self.heatmap = nn.Conv2d(previous, 1, 1)

    def forward(self, x, valid):
        if (
            x.ndim != 5
            or x.shape[:2] != valid.shape
            or (not valid[:, 0].all())
            or (valid[:, 1:] & ~valid[:, :-1]).any()
        ):
            raise ValueError("Expected right-padded video tensor and valid mask.")
        b, t, c, h, w = x.shape
        maps = self.encoder(x.reshape(b * t, c, h, w))
        tokens = maps.mean((-1, -2)).reshape(b, t, self.width) * valid[..., None]
        features = self.recurrent(tokens)[0]
        heat = F.interpolate(
            self.heatmap(maps), size=(h, w), mode="bilinear", align_corners=False
        )
        return (self.phase(features), self.tool(features), heat.reshape(b, t, h, w), features)


# ================ 05. Dense Motion and Shared-encoder Change ================


class DenseFlowCNN(nn.Module):
    """Two-frame input; forward x/y displacement in pixels."""

    def __init__(self, channels=(24, 32, 32), normalization="none", dropout=0.0):
        super().__init__()
        layers = []
        previous = 2
        for width in channels:
            layers.append(nn.Conv2d(previous, width, 5, padding=2))
            if normalization != "none":
                layers.append(norm_layer(width, 2, normalization))
            layers.append(nn.ReLU())
            if dropout:
                layers.append(nn.Dropout2d(dropout))
            previous = width
        self.net = nn.Sequential(*layers, nn.Conv2d(previous, 2, 3, padding=1))

    def forward(self, x):
        return self.net(x)


class SiameseChange(nn.Module):
    """Shared spatial encoder, signed and absolute feature differences."""

    def __init__(self, dim=2, channels=(8, 16), normalization="none", dropout=0.0):
        super().__init__()
        conv = nn.Conv2d if dim == 2 else nn.Conv3d
        layers = []
        previous = 1
        for width in channels:
            layers.append(conv(previous, width, 3, padding=1))
            if normalization != "none":
                layers.append(norm_layer(width, dim, normalization))
            layers.append(nn.ReLU())
            if dropout:
                layers.append((nn.Dropout2d if dim == 2 else nn.Dropout3d)(dropout))
            previous = width
        self.encoder = nn.Sequential(*layers)
        self.decoder = nn.Sequential(
            conv(2 * previous, previous, 3, padding=1), nn.ReLU(), conv(previous, 1, 1)
        )

    def forward(self, a, b):
        ha, hb = (self.encoder(a), self.encoder(b))
        return self.decoder(torch.cat((hb - ha, (hb - ha).abs()), dim=1))
