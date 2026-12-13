# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Inspect a PyTorch model using one inference-only example tensor."""
import pandas as pd
import torch


def model_summary(model, input_size, *, display=True, forward=None):
    """Return executed leaf layers, output shapes and parameter counts.

    Parameters
    ----------
    model : torch.nn.Module
        Built model; its parameters remain on their current device.
    input_size : tuple[int, ...]
        Full input shape including batch N; e.g. (1, 3, 64, 64) for N, C, H, W
        (batch, channels, height and width).
    display : bool
        Print the table and unique total/trainable parameter counts.

    forward : callable or None
        Optional adapter (model, example_tensor) for native list or named inputs.
        Default calls model(example_tensor). No scientific data are required.

    Returns
    -------
    pandas.DataFrame
        One row per executed leaf module. Shared modules may appear repeatedly;
        the totals in attrs count unique parameters, not repeated calls.

    Notes
    -----
    Assumes a single floating-point tensor input. The forward pass runs in eval
    mode without gradients and restores module training modes. Parameter bytes
    are not a measurement of actual peak memory or training memory.
    """
    if not input_size or any(int(v) < 1 for v in input_size):
        raise ValueError("input_size must contain positive dimensions.")
    params = list(model.parameters())
    ref = next((p for p in params if p.is_floating_point()), None)
    device = ref.device if ref is not None else torch.device("cpu")
    dtype = ref.dtype if ref is not None else torch.float32
    modes = [(m, m.training) for m in model.modules()]
    rows, hooks = [], []

    def shape(output):
        if isinstance(output, torch.Tensor):
            return tuple(output.shape)
        if isinstance(output, (list, tuple)):
            return [shape(v) for v in output]
        if isinstance(output, dict):
            return {k: shape(v) for k, v in output.items()}
        return type(output).__name__

    def capture(name):
        def hook(module, inputs, output):
            own = list(module.parameters(recurse=False))
            rows.append({"layer": name or type(module).__name__,
                         "type": type(module).__name__, "output_shape": shape(output),
                         "parameters": sum(p.numel() for p in own),
                         "trainable": sum(p.numel() for p in own if p.requires_grad)})
        return hook

    try:
        for name, module in model.named_modules():
            if not list(module.children()):
                hooks.append(module.register_forward_hook(capture(name)))
        model.eval()
        devices = [device.index or 0] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices), torch.inference_mode():
            example = torch.zeros(tuple(input_size), device=device, dtype=dtype)
            if forward is None:
                model(example)
            else:
                forward(model, example)
    finally:
        for hook in hooks:
            hook.remove()
        for module, mode in modes:
            module.training = mode
    table = pd.DataFrame(rows)
    total = sum(p.numel() for p in params)
    trainable = sum(p.numel() for p in params if p.requires_grad)
    table.attrs.update(total_parameters=total, trainable_parameters=trainable,
                       non_trainable_parameters=total - trainable,
                       parameter_bytes=sum(p.numel() * p.element_size() for p in params))
    if display:
        print(table.to_string(index=False))
        print(f"Total parameters: {total:,} | Trainable: {trainable:,} | Frozen: {total - trainable:,}")
        print(f"Parameter storage: {table.attrs['parameter_bytes'] / 2**20:.3f} MiB")
    return table
