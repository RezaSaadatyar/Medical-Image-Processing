"""Compatibility checks for the frozen Notebook 02 encoder used in Notebook 04."""


def validate_hybrid_checkpoint(saved, base_recipe, dataset_signature, num_classes):
    """Allow recorded training overrides while enforcing the hybrid input contract."""
    cfg = saved.get("effective_configuration")
    if not isinstance(cfg, dict) or cfg.get("model") != "cnn":
        raise ValueError("Expected the unweighted Notebook 02 CNN with its training metadata.")
    expected = dict(base_recipe)
    if "exploratory_configuration" in saved.get("recipe", {}):
        expected["exploratory_configuration"] = cfg
    if saved.get("recipe") != expected:
        raise ValueError("CNN recipe or recorded settings differ from the fitted run.")
    if not dataset_signature or cfg.get("dataset") != dataset_signature:
        raise ValueError("CNN and Notebook 04 use different dataset manifests.")
    prep = cfg.get("preprocessing", {})
    if (prep.get("normalization") != "ImageNet" or prep.get("image_size") != 64
            or prep.get("validation_augmentation") is not False):
        raise ValueError("Hybrid features require 64-pixel ImageNet-normalized CNN inputs.")
    arch = saved.get("model_configuration")
    if (not isinstance(arch, dict) or arch != cfg.get("architecture")
            or arch.get("input_channels") != 3 or arch.get("num_classes") != num_classes
            or arch.get("dimensions") != 2 or not arch.get("filters")
            or arch["filters"][-1] != 128 or arch.get("dense_units")):
        raise ValueError("Expected an RGB CNN with a 128-dimensional pooled representation.")
    if not isinstance(saved.get("fit_id"), str) or not saved["fit_id"]:
        raise ValueError("The Notebook 02 CNN lacks a fit identity.")
    return saved["fit_id"]
