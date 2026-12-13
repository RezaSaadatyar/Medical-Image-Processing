# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Reusable PyTorch restoration and complex MRI reconstruction models."""

import torch
from torch import nn
from torch.nn import functional as F

# ========================== 01. Convolutional Layers =========================


def norm(width, dim, kind):
    from math import gcd

    if kind == "none":
        return nn.Identity()
    if kind == "group":
        return nn.GroupNorm(gcd(width, 4), width)
    if kind == "batch":
        return (nn.BatchNorm2d if dim == 2 else nn.BatchNorm3d)(width)
    raise ValueError("Unknown normalization.")


def conv_layers(
    cin, cout, widths, dim=2, normalization="none", dropout=0.0, activation=nn.ReLU
):
    conv = nn.Conv2d if dim == 2 else nn.Conv3d
    layers = []
    if not widths or min(widths) < 1 or not 0 <= dropout < 1:
        raise ValueError("Invalid widths/dropout.")
    for width in widths:
        layers += [conv(cin, width, 3, padding=1)]
        if normalization != "none":
            layers.append(norm(width, dim, normalization))
        layers.append(activation())
        if dropout:
            layers.append((nn.Dropout2d if dim == 2 else nn.Dropout3d)(dropout))
        cin = width
    return nn.Sequential(*layers, conv(cin, cout, 3, padding=1))


# ======================= 02. Residual Image Restoration ======================


class RestorationNet(nn.Module):
    """Small residual encoder–decoder with a spatial skip, input N,1,H,W."""

    def __init__(self, width=16, depth=2, normalization="none", dropout=0.0):
        super().__init__()
        layers = []
        cin = 1
        for _ in range(depth):
            layers.append(nn.Conv2d(cin, width, 3, padding=1))
            if normalization != "none":
                layers.append(norm(width, 2, normalization))
            layers.append(nn.ReLU())
            if dropout:
                layers.append(nn.Dropout2d(dropout))
            cin = width
        if depth < 1:
            raise ValueError("depth must be positive.")
        self.enc = nn.Sequential(*layers)
        self.mid = nn.Sequential(
            nn.AvgPool2d(2),
            nn.Conv2d(width, 2 * width, 3, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(2 * width, width, 2, stride=2),
            nn.ReLU(),
        )
        self.out = nn.Conv2d(2 * width, 1, 3, padding=1)

    def forward(self, x):
        height, width = x.shape[-2:]
        features = self.enc(F.pad(x, (0, width % 2, 0, height % 2)))
        residual = self.out(torch.cat([features, self.mid(features)], dim=1))
        return x + residual[..., :height, :width]


# ===================== 03. Complex Cartesian MRI Encoding ====================


def torch_fft(x):
    return torch.fft.fftshift(
        torch.fft.fft2(torch.fft.ifftshift(x, dim=(-2, -1)), norm="ortho"), dim=(-2, -1)
    )


def torch_ifft(x):
    return torch.fft.fftshift(
        torch.fft.ifft2(torch.fft.ifftshift(x, dim=(-2, -1)), norm="ortho"), dim=(-2, -1)
    )


def encode(x, s, m):
    return m * torch_fft(x[:, None] * s)


def adjoint(y, s, m):
    return (s.conj() * torch_ifft(y * m)).sum(1)


def channels(x):
    return torch.stack([x.real, x.imag], dim=1)


def complex_image(x):
    return torch.complex(x[:, 0], x[:, 1])


# ======================== 04. Learned Inverse Solvers ========================


class UnrolledMRI(nn.Module):
    """Finite-depth learned prior and explicit gradient data step; not DEQ."""

    def __init__(
        self,
        steps=4,
        width=12,
        channels=None,
        normalization="none",
        dropout=0.0,
        prior_scale=0.1,
    ):
        super().__init__()
        self.steps = steps
        self.prior_scale = prior_scale
        self.prior = nn.ModuleList(
            [
                conv_layers(
                    2, 2, channels or [width], normalization=normalization, dropout=dropout
                )
                for _ in range(steps)
            ]
        )
        self.step_logits = nn.Parameter(torch.zeros(steps))

    def extra_repr(self):
        return f"steps={self.steps}, prior_scale={self.prior_scale}"

    def forward(self, y, s, m):
        x = adjoint(y, s, m)
        for i, net in enumerate(self.prior):
            x = x - torch.sigmoid(self.step_logits[i]) * adjoint(encode(x, s, m) - y, s, m)
            x = x + self.prior_scale * complex_image(net(channels(x)))
        return x


class ContractiveEquilibrium(nn.Module):
    """A small trainable equilibrium prior with an exact linear fixed point.

    Teaching architecture: f(z,b)=a*G(z)+(1-a)*b, ||G||<=1 (periodic average).
    Trainable a in (0,0.9); implicit solution is diagonal in the Fourier basis.
    The differentiable exact solution avoids pretending finite unrolling is DEQ.
    """

    def __init__(self, max_coefficient=0.9):
        super().__init__()
        if not 0 < max_coefficient < 1:
            raise ValueError("Coefficient must be contractive")
        self.max_coefficient = max_coefficient
        self.logit = nn.Parameter(torch.tensor(0.0))

    def extra_repr(self):
        return f"max_coefficient={self.max_coefficient}"

    def coefficient(self):
        return self.max_coefficient * torch.sigmoid(self.logit)

    def forward(self, b):
        a = self.coefficient()
        ny, nx = b.shape[-2:]
        ky = 2 * torch.pi * torch.fft.fftfreq(ny, device=b.device)[:, None]
        kx = 2 * torch.pi * torch.fft.fftfreq(nx, device=b.device)[None, :]
        eig = (1 + 2 * torch.cos(ky) + 2 * torch.cos(kx)) / 5
        return torch.fft.ifft2((1 - a) * torch.fft.fft2(b) / (1 - a * eig))


class ImplicitMRIEquilibrium(nn.Module):
    """Contractive nonlinear, data-informed equilibrium with implicit VJP.

    Assumes unitary encoding and pointwise normalised coil maps. For 0 < rho
    < 0.8, gradient step size <= 1 and non-expansive component-wise tanh,
    the mapping is contractive. Small scalar learned prior, not VarNet/RED.
    """

    def __init__(self, tolerance=1e-6, max_iterations=80):
        super().__init__()
        self.logit = nn.Parameter(torch.tensor(0.0))
        self.tolerance = tolerance
        self.max_iterations = max_iterations
        self.last_forward = []
        self.last_backward = []

    def extra_repr(self):
        return f"tolerance={self.tolerance}, max_iterations={self.max_iterations}"

    def mapping(self, z, y, s, m, b):
        rho = 0.8 * torch.sigmoid(self.logit)
        q = z - 0.8 * adjoint(encode(z, s, m) - y, s, m)
        nonlinear = complex_image(torch.tanh(channels(q)))
        return (1 - rho) * b + rho * nonlinear

    def _solve(self, y, s, m, b):
        z = b
        self.last_forward = []
        for i in range(self.max_iterations):
            q = self.mapping(z, y, s, m, b)
            err = float((q - z).norm() / z.norm().clamp_min(1e-8))
            self.last_forward.append(err)
            z = q
            if err <= self.tolerance:
                return z
        raise RuntimeError("Equilibrium forward solver did not meet tolerance")

    def forward(self, y, s, m):
        power = s.abs().square().sum(1)
        if not torch.allclose(power, torch.ones_like(power), atol=1e-5, rtol=1e-5):
            raise ValueError("Equilibrium requires normalised coil maps")
        b = adjoint(y, s, m)
        with torch.no_grad():
            zstar = self._solve(y, s, m, b)
        if not torch.is_grad_enabled():
            return zstar
        z = zstar.detach().requires_grad_(True)
        f = self.mapping(z, y, s, m, b)
        out = f + (zstar - f).detach()

        def implicit_vjp(g):
            # Solve v = g + J_f^H v. Complex PyTorch VJP follows the real loss.
            v = g
            self.last_backward = []
            for _ in range(self.max_iterations):
                (jv,) = torch.autograd.grad(f, z, v, retain_graph=True)
                q = g + jv
                err = float((q - v).norm() / v.norm().clamp_min(1e-8))
                self.last_backward.append(err)
                v = q
                if err <= self.tolerance:
                    return v
            raise RuntimeError("Equilibrium backward solver did not meet tolerance")

        out.register_hook(implicit_vjp)
        return out
