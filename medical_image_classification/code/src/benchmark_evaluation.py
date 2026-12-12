"""Restore and evaluate frozen PathMNIST models on the held-out cohort."""

import numpy as np
import torch
from torch.utils.data import TensorDataset

from classical_models import classical_logits, describe_source, restore_classical
from config import CLASSICAL_ORDER, CNN_ORDER, FEATURE_BATCH, SETTINGS, TRANSFER_ORDER
from data_loader import make_loader
from evaluation import prediction_table, reconcile, require_matching_fit
from extended_models import extended_descriptors, restore_extended
from hybrid_models import hybrid_features
from image_models import linear_head, make_classifier, make_encoder
from training import checkpoint_identity, extract_features, feature_loader, predict, restore_model


def score_frozen_classifier(name, corruption=None, *, test_source, test_y, prior,
                            checkpoint_dir, raw_dir, device, val_tables):
    """Score one fixed model on the held-out cohort or a specified perturbation."""
    ids, labels = np.arange(len(test_y)), test_y
    fit_id, cnn_dependency = None, None
    if name != "class_prior" and name not in CLASSICAL_ORDER:
        fit_id, cnn_dependency = checkpoint_identity(name, checkpoint_dir / f"{name}.pt")
        require_matching_fit(val_tables[name], fit_id, name)
        if name in ("vit_cnn_moments", "vit_cnn"):
            cnn_fit_id, _ = checkpoint_identity("small_cnn", checkpoint_dir / "small_cnn.pt")
            require_matching_fit(val_tables["small_cnn"], cnn_fit_id, "small_cnn")
            if cnn_dependency != cnn_fit_id:
                raise ValueError(f"{name}: hybrid head uses a different CNN fit; rerun Notebook 04.")
    if name == "class_prior":
        logits = np.tile(np.log(prior.probability.to_numpy()), (len(ids), 1))
    elif name in CLASSICAL_ORDER:
        if name == "hog_colour_logistic":
            model = restore_classical(checkpoint_dir / f"{name}.joblib")
            fit_id = getattr(model, "fit_id", None)
            require_matching_fit(val_tables[name], fit_id, name)
            x = describe_source(test_source, corruption=corruption)
        else:
            model = restore_extended(name, checkpoint_dir / f"{name}.joblib")
            fit_id = getattr(model, "fit_id", None)
            require_matching_fit(val_tables[name], fit_id, name)
            x = extended_descriptors(
                test_source, corruption=corruption,
                cache_dir=raw_dir / "classical_features",
            )
        logits = classical_logits(model, x)
        del model, x
    elif name in CNN_ORDER + TRANSFER_ORDER:
        cfg = SETTINGS[name]
        model = restore_model(name, make_classifier(name, pretrained=False),
                              checkpoint_dir / f"{name}.pt", device,
                              expected_fit_id=fit_id)
        ids, labels, logits = predict(model, make_loader(test_source, test_y,
            cfg["size"], cfg["batch"], corruption=corruption), device)
        del model
    else:
        encoder_name = "dinov2_small" if name == "dinov2_small" else "vit_b16"
        encoder, width = make_encoder(encoder_name)
        features = extract_features(encoder, make_loader(test_source, test_y,
            224, FEATURE_BATCH, corruption=corruption), device)
        del encoder
        if name in ("vit_cnn_moments", "vit_cnn"):
            features = hybrid_features(test_source, test_y, features, device,
                                       checkpoint_dir / "small_cnn.pt", corruption,
                                       cnn_fit_id=cnn_dependency)
            if name == "vit_cnn":
                features = TensorDataset(features.tensors[0][:, :-13],
                                         *features.tensors[1:])
        model = restore_model(name, linear_head(features.tensors[0].shape[1]),
                              checkpoint_dir / f"{name}.pt", device,
                              expected_fit_id=fit_id,
                              expected_cnn_fit_id=cnn_dependency)
        ids, labels, logits = predict(model, feature_loader(features, 256), device)
        del model, features
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return reconcile(prediction_table(name, "test", ids, labels, logits,
                                      fit_id=fit_id),
                     test_y, "test")
