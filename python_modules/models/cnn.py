"""Configurable compact image CNN; returns logits, not probabilities."""
from collections.abc import Sequence
from torch import nn


def CNN(input_channels: int, num_classes: int, filters: Sequence[int] = (32, 64, 128),
        *, kernel_size: int = 3, stride: int = 1, padding: int | None = None,
        activation: str = "relu", batch_norm: bool = True, dropout: float = 0.2,
        pooling: str = "max", pool_after: Sequence[int] | None = None,
        global_pooling: str = "avg", initialization: str = "default") -> nn.Sequential:
    """Build a channel-first 2D classifier with configurable stages.

    Defaults preserve the original three-block PathMNIST CNN, including
    sequential state-dict keys. Pool indices are zero-based; by default pool
    after every stage except the last. Dropout is applied to the pooled vector.
    """
    filters = tuple(filters)
    if min(input_channels, num_classes, kernel_size, stride, *filters) < 1 or not filters:
        raise ValueError("Channels, filters, kernel and stride must be positive.")
    if not 0 <= dropout < 1:
        raise ValueError("dropout must be in [0, 1).")
    if padding is None:
        padding = kernel_size // 2
    if padding < 0:
        raise ValueError("padding must be nonnegative.")
    activations = {"relu": nn.ReLU, "gelu": nn.GELU, "leaky_relu": nn.LeakyReLU}
    pools = {"max": nn.MaxPool2d, "avg": nn.AvgPool2d}
    globals_ = {"avg": nn.AdaptiveAvgPool2d, "max": nn.AdaptiveMaxPool2d}
    if activation not in activations or pooling not in (*pools, "none") or global_pooling not in globals_:
        raise ValueError("Unsupported activation or pooling.")
    if initialization not in ("default", "kaiming", "xavier"):
        raise ValueError("Unsupported initialization.")
    positions = set(range(len(filters)-1) if pool_after is None else pool_after)
    if any(i < 0 or i >= len(filters) for i in positions):
        raise ValueError("pool_after contains an invalid stage index.")
    layers = conv_feature_layers(
        input_channels, filters, kernel_size=kernel_size, stride=stride, padding=padding,
        activation=activation, normalization="batch" if batch_norm else "none",
        pooling=pooling, pool_after=positions,
    )
    previous = filters[-1]
    layers.extend([globals_[global_pooling](1), nn.Flatten()])
    if dropout:
        layers.append(nn.Dropout(dropout))
    layers.append(nn.Linear(previous, num_classes))
    model = nn.Sequential(*layers)
    if initialization != "default":
        for layer in model:
            if isinstance(layer, (nn.Conv2d, nn.Linear)):
                if initialization == "kaiming":
                    nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
                else:
                    nn.init.xavier_uniform_(layer.weight)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)
    return model


def conv_feature_layers(input_channels, filters, *, kernel_size=3, stride=1, padding=None,
                        activation="relu", normalization="none", dropout=0.,
                        pooling="max", pool_after=()):
    """Build reusable 2D feature stages with explicit normalization and pooling."""
    filters = tuple(filters)
    activations = {"relu": nn.ReLU, "gelu": nn.GELU, "leaky_relu": nn.LeakyReLU, "silu": nn.SiLU}
    pools = {"max": nn.MaxPool2d, "avg": nn.AvgPool2d}
    if not filters or min(input_channels, kernel_size, stride, *filters) < 1:
        raise ValueError("Channels, filters, kernel and stride must be positive.")
    if normalization not in ("none", "batch", "first_batch", "group") or not 0 <= dropout < 1:
        raise ValueError("Unsupported normalization or dropout.")
    if activation not in activations or pooling not in (*pools, "none"):
        raise ValueError("Unsupported activation or pooling.")
    padding = kernel_size // 2 if padding is None else padding
    positions = set(pool_after)
    if padding < 0 or not positions.issubset(range(len(filters))):
        raise ValueError("Invalid padding or pooling stage.")
    layers = []
    previous = input_channels
    for index, width in enumerate(filters):
        layers.append(nn.Conv2d(previous, width, kernel_size, stride=stride, padding=padding))
        if normalization == "batch" or normalization == "first_batch" and index == 0:
            layers.append(nn.BatchNorm2d(width))
        elif normalization == "group":
            layers.append(nn.GroupNorm(1, width))
        layers.append(activations[activation]())
        if dropout:
            layers.append(nn.Dropout2d(dropout))
        if pooling != "none" and index in positions:
            layers.append(pools[pooling](2))
        previous = width
    return layers
