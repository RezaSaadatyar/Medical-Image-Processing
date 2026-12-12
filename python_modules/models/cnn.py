# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Independent, configurable 1D, 2D and 3D convolutional classifiers."""
from collections.abc import Sequence
from copy import deepcopy
from numbers import Integral, Real

from torch import nn


# ======================== 01. Configuration Utilities =========================
def _stages(value, count, name, *, spatial=False):
    """Broadcast a scalar or spatial tuple; a list describes individual stages."""
    if isinstance(value, list) or (isinstance(value, tuple) and not spatial):
        if len(value) != count:
            raise ValueError(f"{name}: expected {count} stage values, got {len(value)}.")
        return list(value)
    return [value] * count


def _positive_spatial(value, dimensions, name, *, allow_zero=False):
    values = (value,) * dimensions if isinstance(value, Integral) else value
    if not isinstance(values, (tuple, list)) or len(values) != dimensions or any(
        not isinstance(v, Integral) or isinstance(v, bool) or v < (0 if allow_zero else 1)
        for v in values
    ):
        raise ValueError(f"{name}: expected {dimensions} valid spatial integers.")
    return tuple(int(v) for v in values)


def _activation(name):
    choices = {"relu": nn.ReLU, "gelu": nn.GELU, "leaky_relu": nn.LeakyReLU,
               "silu": nn.SiLU, "elu": nn.ELU, "tanh": nn.Tanh,
               "sigmoid": nn.Sigmoid, "none": nn.Identity, None: nn.Identity}
    if name not in choices:
        raise ValueError(f"Unsupported activation: {name!r}.")
    return choices[name]()


def _dropout(value, name):
    if not isinstance(value, Real) or not 0 <= value < 1:
        raise ValueError(f"{name} must be in [0, 1).")
    return float(value)


# ========================== 02. CNN Model Factory ============================
def CNN(input_channels: int, num_classes: int, filters: Sequence[int] = (32, 64, 128),
        *, dimensions: int = 2, kernel_size=3, stride=1, padding=None,
        dilation=1, groups=1, activation="relu", batch_norm=True,
        normalization=None, norm_groups=1, dropout: float = 0.2,
        stage_dropout=0.0, head_dropout=None, pooling="max", pool_after=None,
        pool_size=2, pool_stride=None, global_pooling="avg", dense_units=(),
        dense_activation="relu", dense_dropout=0.0,
        initialization="default") -> nn.Sequential:
    """Build an independent, channel-first CNN for classification or feature use.

    Parameters
    ----------
    input_channels, num_classes : int
        Number of input channels C and output logits K, respectively. For a
        binary BCE objective, K may be 1; for multiclass CE, K is the class count.
    filters : sequence of int
        Output channels per convolutional stage; its length sets network depth.
    dimensions : {1, 2, 3}
        Spatial dimensionality, not the rank including batch and channels.
    kernel_size, stride, padding, dilation : int, tuple, or list
        Shared scalar or spatial tuple, or a list containing one scalar/tuple
        per stage. None padding uses half the kernel width (legacy behaviour);
        'same' and 'valid' follow PyTorch. 'same' requires unit stride.
    groups : int or sequence of int
        Convolution groups; must divide both input and output channels.
    activation : str or sequence of str
        Stage activation: relu, gelu, leaky_relu, silu, elu, tanh, sigmoid, none.
    batch_norm : bool or sequence of bool
        Backward-compatible stage-wise batch normalisation selector. Used when
        normalization is None. True selects BatchNorm, False disables it.
    normalization : str or sequence of str/None, optional
        Explicit stage normalisation: batch, group, none (or None in a list).
        Overrides batch_norm. GroupNorm uses norm_groups groups per stage.
    norm_groups : int or sequence of int
        GroupNorm group count; must divide the corresponding filter count.
    dropout : float
        Legacy dropout on the pooled feature vector; retained for compatibility.
    stage_dropout : float or sequence of float
        Spatial channel dropout after the stage activation, before pooling.
        A zero disables dropout for that stage.
    head_dropout : float or None
        Overrides legacy dropout on the pooled feature vector, if provided.
    pooling : str or sequence of str/None
        max, avg, none or None. A scalar pools after every stage except the last
        by default; a sequence explicitly specifies pooling at each stage.
    pool_after : sequence of int or None
        Optional zero-based stage indices that permit pooling.
    pool_size, pool_stride : int, tuple, or list
        Pooling window and stride per stage (None stride uses window size).
        None is allowed for stages with disabled pooling.
    global_pooling : {'avg', 'max'}
        Adaptive spatial pooling to one value per channel.
    dense_units : sequence of int
        Optional hidden fully connected widths; empty means direct output layer.
    dense_activation, dense_dropout : scalar or sequence
        Activation and dropout probability for each hidden fully connected layer.
    initialization : {'default', 'kaiming', 'xavier'}
        Parameter initialisation; default keeps native PyTorch initialisation.

    Input shape
    -----------
    1D: (N, C, L); 2D: (N, C, H, W); 3D: (N, C, D, H, W).
    N = batch size; C = input channels; L = sequence length; D = volume depth;
    H = height; W = width. PyTorch uses channel-first tensors.

    Returns
    -------
    torch.nn.Sequential
        A network returning raw logits of shape (N, K), where K = num_classes.
        No softmax or sigmoid is applied to the output. The default 2D
        architecture retains the original PathMNIST state-dict keys and layout.
        ``model.cnn_configuration`` records the arguments used to rebuild it.

    Raises
    ------
    ValueError
        Inconsistent stage counts, invalid spatial parameters, group counts,
        dropout probabilities or unsupported options. Input spatial sizes must
        also be large enough for the chosen convolution and pooling operations.

    Examples
    --------
    >>> model = CNN(3, 9, dimensions=2, filters=[32, 64, 128])
    >>> model = CNN(1, 4, dimensions=1, filters=[16, 32],
    ...             kernel_size=[7, 3], stage_dropout=[0.1, 0.2],
    ...             pooling=['max', None], head_dropout=0.3)
    >>> model = CNN(1, 2, dimensions=3, filters=[8, 16],
    ...             kernel_size=(3, 3, 3), pooling=['max', None])
    """
    if not isinstance(dimensions, Integral) or isinstance(dimensions, bool) or dimensions not in (1, 2, 3):
        raise ValueError("dimensions must be 1, 2 or 3.")
    filters, dense_units = tuple(filters), tuple(dense_units)
    if not filters or any(not isinstance(v, Integral) or isinstance(v, bool) or v < 1
                          for v in (input_channels, num_classes, *filters, *dense_units)):
        raise ValueError("Input/output channels and layer widths must be positive integers.")
    if global_pooling not in ("avg", "max") or initialization not in ("default", "kaiming", "xavier"):
        raise ValueError("Unsupported global pooling or initialization.")
    count = len(filters)
    spatial = {key: _stages(value, count, key, spatial=True) for key, value in {
        "kernel_size": kernel_size, "stride": stride, "padding": padding,
        "dilation": dilation, "pool_size": pool_size, "pool_stride": pool_stride}.items()}
    settings = {key: _stages(value, count, key) for key, value in {
        "groups": groups, "activation": activation, "norm_groups": norm_groups,
        "stage_dropout": stage_dropout, "pooling": pooling}.items()}
    if normalization is None:
        flags = _stages(batch_norm, count, "batch_norm")
        if any(not isinstance(flag, bool) for flag in flags):
            raise ValueError("batch_norm requires boolean values.")
        norms = ["batch" if flag else "none" for flag in flags]
    else:
        norms = _stages(normalization, count, "normalization")
    if pool_after is None:
        positions = set(range(count if isinstance(pooling, (list, tuple)) else count - 1))
    else:
        positions = set(pool_after)
        if not positions.issubset(range(count)):
            raise ValueError("pool_after contains an invalid stage index.")
    conv = (nn.Conv1d, nn.Conv2d, nn.Conv3d)[dimensions - 1]
    batch = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)[dimensions - 1]
    spatial_dropout = (nn.Dropout1d, nn.Dropout2d, nn.Dropout3d)[dimensions - 1]
    pools = {"max": (nn.MaxPool1d, nn.MaxPool2d, nn.MaxPool3d)[dimensions - 1],
             "avg": (nn.AvgPool1d, nn.AvgPool2d, nn.AvgPool3d)[dimensions - 1]}
    globals_ = {"max": (nn.AdaptiveMaxPool1d, nn.AdaptiveMaxPool2d, nn.AdaptiveMaxPool3d)[dimensions - 1],
                "avg": (nn.AdaptiveAvgPool1d, nn.AdaptiveAvgPool2d, nn.AdaptiveAvgPool3d)[dimensions - 1]}
    layers, previous = [], input_channels
    for i, width in enumerate(filters):
        k = _positive_spatial(spatial["kernel_size"][i], dimensions, "kernel_size")
        s = _positive_spatial(spatial["stride"][i], dimensions, "stride")
        d = _positive_spatial(spatial["dilation"][i], dimensions, "dilation")
        p = spatial["padding"][i]
        if p is None:
            p = tuple(v // 2 for v in k)
        elif isinstance(p, str):
            if p not in ("same", "valid") or (p == "same" and any(v != 1 for v in s)):
                raise ValueError("Invalid convolution padding or stride for 'same'.")
        else:
            p = _positive_spatial(p, dimensions, "padding", allow_zero=True)
        g = settings["groups"][i]
        if not isinstance(g, Integral) or g < 1 or previous % g or width % g:
            raise ValueError(f"Stage {i + 1}: groups must divide both channel counts.")
        layers.append(conv(previous, width, k, stride=s, padding=p, dilation=d, groups=g))
        norm = norms[i]
        if norm == "batch":
            layers.append(batch(width))
        elif norm == "group":
            ng = settings["norm_groups"][i]
            if not isinstance(ng, Integral) or ng < 1 or width % ng:
                raise ValueError(f"Stage {i + 1}: norm_groups must divide filters.")
            layers.append(nn.GroupNorm(ng, width))
        elif norm not in (None, "none"):
            raise ValueError(f"Unsupported normalization: {norm!r}.")
        layers.append(_activation(settings["activation"][i]))
        rate = _dropout(settings["stage_dropout"][i], "stage_dropout")
        if rate:
            layers.append(spatial_dropout(rate))
        pool = settings["pooling"][i]
        if pool not in (*pools, None, "none"):
            raise ValueError(f"Unsupported pooling: {pool!r}.")
        if pool in pools and i in positions:
            size = _positive_spatial(spatial["pool_size"][i], dimensions, "pool_size")
            step = spatial["pool_stride"][i]
            step = size if step is None else _positive_spatial(step, dimensions, "pool_stride")
            window = spatial["pool_size"][i]
            stride_arg = spatial["pool_stride"][i]
            layers.append(pools[pool](window if isinstance(window, Integral) else size,
                                      stride=stride_arg if isinstance(stride_arg, Integral) else
                                      (None if stride_arg is None else step)))
        previous = width
    layers.extend([globals_[global_pooling](1), nn.Flatten()])
    rate = _dropout(dropout if head_dropout is None else head_dropout, "head_dropout")
    if rate:
        layers.append(nn.Dropout(rate))
    activations = _stages(dense_activation, len(dense_units), "dense_activation")
    drops = _stages(dense_dropout, len(dense_units), "dense_dropout")
    for width, act, drop in zip(dense_units, activations, drops):
        layers.extend([nn.Linear(previous, width), _activation(act)])
        rate = _dropout(drop, "dense_dropout")
        if rate:
            layers.append(nn.Dropout(rate))
        previous = width
    layers.append(nn.Linear(previous, num_classes))
    model = nn.Sequential(*layers)
    # A plain configuration attribute does not alter state-dict keys or layout.
    model.cnn_configuration = deepcopy(dict(
        input_channels=input_channels, num_classes=num_classes, filters=filters,
        dimensions=dimensions, kernel_size=kernel_size, stride=stride, padding=padding,
        dilation=dilation, groups=groups, activation=activation, batch_norm=batch_norm,
        normalization=normalization, norm_groups=norm_groups, dropout=dropout,
        stage_dropout=stage_dropout, head_dropout=head_dropout, pooling=pooling,
        pool_after=None if pool_after is None else tuple(pool_after), pool_size=pool_size,
        pool_stride=pool_stride, global_pooling=global_pooling, dense_units=dense_units,
        dense_activation=dense_activation, dense_dropout=dense_dropout,
        initialization=initialization,
    ))
    if initialization != "default":
        for layer in model:
            if isinstance(layer, (conv, nn.Linear)):
                if initialization == "kaiming":
                    nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
                else:
                    nn.init.xavier_uniform_(layer.weight)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)
    return model


# ======================= 03. Legacy Feature Stage Helper ======================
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
