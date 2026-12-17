"""Validate a saved classification fit independently of current training defaults."""


from config import ENCODER_ORDER


def validate_fit(saved, reference, dataset_signature=None):
    name = reference["model"]
    cfg = saved.get("effective_configuration")
    recorded = saved.get("recipe", {})
    if cfg is None:
        # Legacy checkpoints lack reconstruction metadata.
        if recorded != reference:
            raise ValueError(f"{name}: incompatible legacy checkpoint without fit settings.")
        return
    if not isinstance(cfg, dict) or cfg.get("model") != name:
        raise ValueError(f"{name}: checkpoint model identity differs.")
    # Optimisation choices do not define the inference input or feature space.
    training_keys = {"epochs", "lr", "batch", "weight_decay", "seed", "size"}
    protocol = {k: v for k, v in reference.items() if k not in training_keys}
    actual = {k: v for k, v in recorded.items()
              if k not in training_keys and k != "exploratory_configuration"}
    if actual != protocol or recorded.get("exploratory_configuration", cfg) != cfg:
        raise ValueError(f"{name}: inconsistent checkpoint protocol or recorded settings.")
    if dataset_signature is not None and cfg.get("dataset") != dataset_signature:
        raise ValueError(f"{name}: checkpoint belongs to a different dataset manifest.")
    if cfg.get("architecture") != saved.get("model_configuration"):
        raise ValueError(f"{name}: inconsistent architecture metadata.")
    prep, settings = cfg.get("preprocessing", {}), cfg.get("settings", {})
    size, batch = settings.get("size"), settings.get("batch")
    if (not isinstance(size, int) or not isinstance(batch, int) or min(size, batch) < 1
            or prep.get("image_size") != size or prep.get("normalization") != "ImageNet"
            or prep.get("validation_augmentation") is not False):
        raise ValueError(f"{name}: incompatible evaluation preprocessing.")
    # Notebook 03 also stored feature_signature=None in earlier checkpoints.
    if name in ENCODER_ORDER and (
        size != 224 or not cfg.get("feature_signature")
        or cfg.get("cnn_fit_id") != saved.get("cnn_fit_id")
    ):
        raise ValueError(f"{name}: incompatible frozen features or CNN dependency.")
