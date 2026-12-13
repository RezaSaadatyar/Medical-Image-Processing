# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Reusable PyTorch generative image and volumetric completion models."""

import torch
from torch import nn
from torch.nn import functional as F

from .reconstruction import conv_layers

# ================= 01. Latent Variable and Adversarial Models ================


def mlp(cin, cout, widths, activation=nn.ReLU, dropout=0.0, normalization="none"):
    layers = []
    for w in widths:
        layers.append(nn.Linear(cin, w))
        if normalization == "layer":
            layers.append(nn.LayerNorm(w))
        elif normalization == "batch":
            layers.append(nn.BatchNorm1d(w))
        elif normalization != "none":
            raise ValueError("Unsupported MLP normalization")
        layers.append(activation())
        if dropout:
            layers.append(nn.Dropout(dropout))
        cin = w
    return nn.Sequential(*layers, nn.Linear(cin, cout))


class VAE(nn.Module):
    def __init__(
        self,
        n=32,
        latent=12,
        conditions=2,
        widths=(128,),
        dropout=0.0,
        normalization="none",
        kl_weight=0.1,
    ):
        super().__init__()
        self.n = n
        self.latent = latent
        self.kl_weight = kl_weight
        self.encoder = mlp(
            n * n + conditions, 2 * latent, widths, dropout=dropout, normalization=normalization
        )
        self.decoder = nn.Sequential(
            *mlp(
                latent + conditions, n * n, widths, dropout=dropout, normalization=normalization
            ),
            nn.Sigmoid(),
        )

    def extra_repr(self):
        return f"n={self.n}, latent={self.latent}, kl_weight={self.kl_weight}"

    def decode(self, z, c):
        return self.decoder(torch.cat([z, c], 1)).reshape(-1, 1, self.n, self.n)

    def forward(self, x, c):
        mu, logvar = self.encoder(torch.cat([x.flatten(1), c], 1)).chunk(2, 1)
        logvar = logvar.clamp(-12, 8)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
        return self.decode(z, c), mu, logvar

    def loss(self, x, c):
        p, mu, lv = self(x, c)
        return (
            F.mse_loss(p, x, reduction="sum") / len(x)
            + self.kl_weight * (-0.5 * (1 + lv - mu.square() - lv.exp()).sum(1)).mean()
        )


class GAN(nn.Module):
    def __init__(
        self, n=32, latent=12, conditions=2, widths=(128,), dropout=0.0, normalization="none"
    ):
        super().__init__()
        self.n = n
        self.latent = latent
        self.generator = nn.Sequential(
            *mlp(
                latent + conditions,
                n * n,
                widths,
                lambda: nn.LeakyReLU(0.2),
                dropout,
                normalization,
            ),
            nn.Sigmoid(),
        )
        self.discriminator = mlp(
            n * n + conditions, 1, widths, lambda: nn.LeakyReLU(0.2), dropout, normalization
        )

    def generate(self, z, c):
        return self.generator(torch.cat([z, c], 1)).reshape(-1, 1, self.n, self.n)

    def logits(self, x, c):
        return self.discriminator(torch.cat([x.flatten(1), c], 1))


# ====================== 02. Diffusion and Flow Matching ======================


class TimeNet(nn.Module):
    """Concatenate time and class conditioning as spatial channels."""

    def __init__(
        self, conditions=2, width=24, channels=None, normalization="none", dropout=0.0
    ):
        super().__init__()
        self.net = conv_layers(
            2 + conditions,
            1,
            channels or [width, width],
            normalization=normalization,
            dropout=dropout,
            activation=nn.SiLU,
        )

    def forward(self, x, t, c):
        ctx = torch.cat([t.reshape(-1, 1), c], 1)[:, :, None, None].expand(
            -1, -1, *x.shape[-2:]
        )
        return self.net(torch.cat([x, ctx], 1))


class DDPM(nn.Module):
    def __init__(self, steps=32, conditions=2, **kwargs):
        super().__init__()
        self.net = TimeNet(conditions, **kwargs)
        self.steps = steps
        if steps < 2:
            raise ValueError("DDPM requires at least two steps")
        beta = torch.linspace(0.0001, 0.15, steps)
        alpha = 1 - beta
        self.register_buffer("beta", beta)
        self.register_buffer("alpha", alpha)
        self.register_buffer("abar", torch.cumprod(alpha, 0))

    def extra_repr(self):
        return f"steps={self.steps}"

    def loss(self, x, c):
        t = torch.randint(self.steps, (len(x),), device=x.device)
        e = torch.randn_like(x)
        a = self.abar[t, None, None, None]
        return F.mse_loss(
            self.net(a.sqrt() * x + (1 - a).sqrt() * e, t / (self.steps - 1), c), e
        )

    @torch.no_grad()
    def sample(self, c, n=32):
        x = torch.randn(len(c), 1, n, n, device=c.device)
        for i in reversed(range(self.steps)):
            e = self.net(x, torch.full((len(c),), i / (self.steps - 1), device=c.device), c)
            mean = (x - self.beta[i] / torch.sqrt(1 - self.abar[i]) * e) / torch.sqrt(
                self.alpha[i]
            )
            var = self.beta[i] * (1 - self.abar[i - 1]) / (1 - self.abar[i]) if i else 0
            x = mean + (torch.sqrt(var) * torch.randn_like(x) if i else 0)
        return x


class RectifiedFlow(nn.Module):
    def __init__(self, conditions=2, **kwargs):
        super().__init__()
        self.net = TimeNet(conditions, **kwargs)

    def loss(self, x, c):
        z = torch.randn_like(x)
        t = torch.rand(len(x), device=x.device)
        a = t[:, None, None, None]
        return F.mse_loss(self.net((1 - a) * z + a * x, t, c), x - z)

    @torch.no_grad()
    def sample(self, c, n=32, steps=32):
        x = torch.randn(len(c), 1, n, n, device=c.device)
        for i in range(steps):
            x = x + self.net(x, torch.full((len(c),), i / steps, device=c.device), c) / steps
        return x


# ==================== 03. Conditional 3D Shape Completion ====================


class CompletionNet(nn.Module):
    """Condition on sparse occupancy, observation mask and periodic phase."""

    def __init__(self, latent=0, channels=(12, 12), normalization="none", dropout=0.0):
        super().__init__()
        self.latent = latent
        self.net = conv_layers(
            4 + latent, 1, channels, dim=3, normalization=normalization, dropout=dropout
        )

    def forward(self, sparse, observed, phase, z=None):
        phase = phase.reshape(-1, 1, 1, 1, 1)
        spatial = sparse.shape[2:]
        parts = [
            sparse,
            observed,
            torch.sin(2 * torch.pi * phase).expand(-1, 1, *spatial),
            torch.cos(2 * torch.pi * phase).expand(-1, 1, *spatial),
        ]
        if self.latent:
            if z is None:
                raise ValueError("Latent code required")
            parts.append(z[:, :, None, None, None].expand(-1, -1, *spatial))
        return self.net(torch.cat(parts, 1))


class ConditionalShapeVAE(nn.Module):
    def __init__(
        self, latent=4, channels=(12, 12), normalization="none", dropout=0.0, kl_weight=0.01
    ):
        super().__init__()
        self.latent = latent
        self.kl_weight = kl_weight
        self.encoder = nn.Sequential(
            nn.Conv3d(3, 8, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool3d(2),
            nn.Flatten(),
            nn.Linear(64, 2 * latent),
        )
        self.decoder = CompletionNet(latent, channels, normalization, dropout)

    def extra_repr(self):
        return f"latent={self.latent}, kl_weight={self.kl_weight}"

    def loss(self, sparse, observed, phase, truth, *, shared_sequence=False):
        """Optimise unknown-voxel BCE and the latent KL penalty."""
        moments = self.encoder(torch.cat((sparse, observed, truth), 1))
        if shared_sequence:
            moments = moments.mean(dim=0, keepdim=True)
        mean, log_variance = moments.chunk(2, dim=1)
        log_variance = log_variance.clamp(-10, 8)
        latent = mean + torch.exp(0.5 * log_variance) * torch.randn_like(mean)
        logits = self.decoder(sparse, observed, phase, latent.expand(len(sparse), -1))
        unknown = ~observed.bool()
        reconstruction = F.binary_cross_entropy_with_logits(logits[unknown], truth[unknown])
        kl = -0.5 * (1 + log_variance - mean.square() - log_variance.exp()).sum(1).mean()
        return reconstruction + self.kl_weight * kl

    def sample(self, sparse, observed, phase, *, shared_sequence=False, generator=None):
        count = 1 if shared_sequence else len(sparse)
        latent = torch.randn(
            count, self.latent, device=sparse.device, dtype=sparse.dtype, generator=generator
        ).expand(len(sparse), -1)
        probability = self.decoder(sparse, observed, phase, latent).sigmoid()
        return torch.where(observed.bool(), sparse, probability)
