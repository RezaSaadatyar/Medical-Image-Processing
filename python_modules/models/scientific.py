# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Reusable PyTorch field regressors and one-dimensional operator architectures."""

import torch
from torch import nn


# ============================= 02. Neural Models =============================
def activation_for(name):
    return {"gelu": nn.GELU, "relu": nn.ReLU, "tanh": nn.Tanh, "silu": nn.SiLU}[name]


def dense_layers(cin, cout, width, depth, activation, normalization, dropout):
    if depth < 1 or width < 1 or not 0 <= dropout < 1 or normalization not in ("none", "layer"):
        raise ValueError("Invalid pointwise architecture.")
    layers = []
    for _ in range(depth):
        layers.append(nn.Linear(cin, width))
        if normalization == "layer":
            layers.append(nn.LayerNorm(width))
        layers.append(activation_for(activation)())
        if dropout:
            layers.append(nn.Dropout(dropout))
        cin = width
    return nn.Sequential(*layers, nn.Linear(cin, cout))


class PointMLP(nn.Module):
    """Local feature baseline, including analytic forcing and coordinates."""

    def __init__(self, width=48, depth=2, activation="gelu", normalization="none", dropout=0.0):
        super().__init__()
        self.net = dense_layers(5, 1, width, depth, activation, normalization, dropout)

    def forward(self, a):
        return self.net(a).squeeze(-1)


class ConvBaseline(nn.Module):
    def __init__(
        self,
        width=32,
        depth=2,
        kernel_size=5,
        activation="gelu",
        normalization="none",
        dropout=0.0,
    ):
        super().__init__()
        if (
            depth < 1
            or width < 1
            or kernel_size < 1
            or kernel_size % 2 == 0
            or not 0 <= dropout < 1
            or normalization not in ("none", "batch", "group")
        ):
            raise ValueError("Invalid convolutional architecture.")
        layers = []
        cin = 5
        for _ in range(depth):
            layers.append(nn.Conv1d(cin, width, kernel_size, padding=kernel_size // 2))
            if normalization == "batch":
                layers.append(nn.BatchNorm1d(width))
            if normalization == "group":
                layers.append(nn.GroupNorm(1, width))
            layers.append(activation_for(activation)())
            if dropout:
                layers.append(nn.Dropout1d(dropout))
            cin = width
        self.net = nn.Sequential(*layers, nn.Conv1d(width, 1, 1))

    def forward(self, a):
        return self.net(a.transpose(1, 2)).squeeze(1)


class SpectralConv(nn.Module):
    """Truncated rFFT multiplier on the final spatial dimension."""

    def __init__(self, width, modes):
        super().__init__()
        self.modes = modes
        self.weight = nn.Parameter(torch.randn(width, width, modes, dtype=torch.cfloat) / width)

    def extra_repr(self):
        return f"modes={self.modes}"

    def forward(self, x):
        spec = torch.fft.rfft(x, dim=-1)
        m = min(self.modes, spec.shape[-1])
        out = spec.new_zeros(x.shape[0], x.shape[1], spec.shape[-1])
        out[:, :, :m] = torch.einsum("bim,iom->bom", spec[:, :, :m], self.weight[:, :, :m])
        return torch.fft.irfft(out, n=x.shape[-1], dim=-1)


class FNO1d(nn.Module):
    """Educational FNO with pointwise skips and a padded non-periodic grid."""

    def __init__(
        self,
        width=24,
        modes=12,
        depth=3,
        activation="gelu",
        normalization="none",
        dropout=0.0,
        padding_fraction=0.125,
    ):
        super().__init__()
        if (
            min(width, modes, depth) < 1
            or not 0 <= dropout < 1
            or padding_fraction <= 0
            or normalization not in ("none", "batch", "group")
        ):
            raise ValueError("Invalid spectral architecture.")
        self.padding_fraction = padding_fraction
        self.lift = nn.Linear(5, width)
        self.spectral = nn.ModuleList([SpectralConv(width, modes) for _ in range(depth)])
        self.local = nn.ModuleList([nn.Conv1d(width, width, 1) for _ in range(depth)])
        self.norms = nn.ModuleList(
            [
                (
                    nn.BatchNorm1d(width)
                    if normalization == "batch"
                    else nn.GroupNorm(1, width) if normalization == "group" else nn.Identity()
                )
                for _ in range(depth)
            ]
        )
        self.act = activation_for(activation)()
        self.dropout = nn.Dropout1d(dropout)
        self.project = nn.Sequential(
            nn.Linear(width, width), activation_for(activation)(), nn.Linear(width, 1)
        )

    def extra_repr(self):
        return f"padding_fraction={self.padding_fraction}"

    def forward(self, a):
        x = self.lift(a).transpose(1, 2)
        n = x.shape[-1]
        x = nn.functional.pad(x, (0, max(1, int(n * self.padding_fraction))))
        for spec, local, norm in zip(self.spectral, self.local, self.norms):
            x = self.dropout(self.act(norm(spec(x) + local(x))))
        return self.project(x[:, :, :n].transpose(1, 2)).squeeze(-1)


class DeepONet(nn.Module):
    """Branch samples forcing and constants; trunk evaluates query coordinate."""

    def __init__(
        self,
        sensors=33,
        width=48,
        depth=1,
        activation="tanh",
        normalization="none",
        dropout=0.0,
    ):
        super().__init__()
        if sensors < 2:
            raise ValueError("At least two sensors required.")
        self.sensors = sensors
        self.branch = dense_layers(
            sensors + 3, width, width, depth, activation, normalization, dropout
        )
        self.trunk = dense_layers(1, width, width, depth, activation, normalization, dropout)
        self.bias = nn.Parameter(torch.zeros(()))

    def forward(self, a):
        forcing = nn.functional.interpolate(
            a[:, :, 0].unsqueeze(1), size=self.sensors, mode="linear", align_corners=True
        ).squeeze(1)
        b = self.branch(torch.cat([forcing, a[:, 0, 1:4]], dim=-1))
        t = self.trunk(a[:, :, 4:5])
        return torch.einsum("bi,bni->bn", b, t) + self.bias


class ChainGraph(nn.Module):
    """A mesh graph surrogate with symmetric nearest-neighbour aggregation."""

    def __init__(self, width=32, depth=4, activation="gelu", normalization="none", dropout=0.0):
        super().__init__()
        if (
            min(width, depth) < 1
            or normalization not in ("none", "layer")
            or not 0 <= dropout < 1
        ):
            raise ValueError("Invalid graph architecture.")
        self.lift = nn.Linear(5, width)
        self.update = nn.ModuleList([nn.Linear(2 * width, width) for _ in range(depth)])
        self.norms = nn.ModuleList(
            [
                nn.LayerNorm(width) if normalization == "layer" else nn.Identity()
                for _ in range(depth)
            ]
        )
        self.act = activation_for(activation)()
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(width, 1)

    def forward(self, a):
        h = self.lift(a)
        for layer, norm in zip(self.update, self.norms):
            n = torch.zeros_like(h)
            n[:, 1:] += h[:, :-1]
            n[:, :-1] += h[:, 1:]
            count = torch.full((1, h.shape[1], 1), 2.0, device=h.device, dtype=h.dtype)
            count[:, [0, -1]] = 1
            h = h + self.drop(self.act(norm(layer(torch.cat([h, n / count], dim=-1)))))
        return self.head(h).squeeze(-1)


class ParametricPINN(nn.Module):
    """Smooth pointwise correction with exact Dirichlet enforcement."""

    def __init__(self, width=48, depth=2, activation="tanh", normalization="none"):
        super().__init__()
        if activation not in ("tanh", "gelu", "silu"):
            raise ValueError("PINN requires smooth second derivatives.")
        self.net = dense_layers(6, 1, width, depth, activation, normalization, 0.0)

    def forward(self, parameters, x):
        if x.ndim != 2 or parameters.shape != (x.shape[0], 5):
            raise ValueError("PINN case/coordinate mismatch.")
        p = parameters[:, None, :].expand(-1, x.shape[1], -1)
        z = x.unsqueeze(-1)
        correction = self.net(torch.cat([p, z], -1)).squeeze(-1)
        return (
            parameters[:, 3, None] * (1 - x)
            + parameters[:, 4, None] * x
            + x * (1 - x) * correction
        )
