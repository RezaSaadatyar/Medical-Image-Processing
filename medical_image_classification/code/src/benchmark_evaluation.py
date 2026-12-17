"""Restore and evaluate frozen PathMNIST models on the held-out cohort."""

from hashlib import sha256
from pathlib import Path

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
from training import (_read_checkpoint, checkpoint_identity, extract_features, feature_loader,
                      predict, read_hybrid_checkpoint)


def score_frozen_classifier(name, corruption=None, *, test_source, test_y, prior,
                            checkpoint_dir, raw_dir, device, val_tables, manifest_path=None):
    """Score one fixed model on the held-out cohort or a specified perturbation."""
    ids, labels = np.arange(len(test_y)), test_y
    fit_id, cnn_dependency = None, None
    if name != "class_prior" and name not in CLASSICAL_ORDER:
        cohort = sha256(Path(manifest_path).read_bytes()).hexdigest() if manifest_path else None
        saved = _read_checkpoint(name, checkpoint_dir / f"{name}.pt", dataset_signature=cohort)
        fit_id, cnn_dependency = saved["fit_id"], saved.get("cnn_fit_id")
        cfg = saved.get("effective_configuration", {})
        settings = cfg.get("settings", SETTINGS[name])
        arch = saved.get("model_configuration") or {}
        require_matching_fit(val_tables[name], fit_id, name)
        if name in ("vit_cnn_moments", "vit_cnn"):
            cnn_state = read_hybrid_checkpoint(checkpoint_dir / "cnn.pt", cohort or cfg.get("dataset"))
            cnn_fit_id = cnn_state["fit_id"]
            require_matching_fit(val_tables["cnn"], cnn_fit_id, "cnn")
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
        options = arch if name in CNN_ORDER else {"dropout": arch.get("dropout")}
        model = make_classifier(name, pretrained=False, **options)
        model.load_state_dict(saved["state_dict"], strict=True)
        model.to(device).eval()
        ids, labels, logits = predict(model, make_loader(test_source, test_y,
            settings["size"], settings["batch"], corruption=corruption), device)
        del model
    else:
        encoder_name = "dinov2_small" if name == "dinov2_small" else "vit_b16"
        encoder, width = make_encoder(encoder_name)
        features = extract_features(encoder, make_loader(test_source, test_y,
            224, FEATURE_BATCH, corruption=corruption), device)
        del encoder
        if name in ("vit_cnn_moments", "vit_cnn"):
            features = hybrid_features(test_source, test_y, features, device,
                                       checkpoint_dir / "cnn.pt", corruption,
                                       cnn_fit_id=cnn_dependency, cnn_state=cnn_state)
            if name == "vit_cnn":
                features = TensorDataset(features.tensors[0][:, :-13],
                                         *features.tensors[1:])
        width = features.tensors[0].shape[1]
        if arch.get("width", width) != width:
            raise ValueError(f"{name}: feature width differs from the trained head.")
        model = linear_head(width, dropout=arch.get("dropout", 0.0))
        model.load_state_dict(saved["state_dict"], strict=True)
        model.to(device).eval()
        ids, labels, logits = predict(model, feature_loader(features, settings["batch"]), device)
        del model, features
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return reconcile(prediction_table(name, "test", ids, labels, logits,
                                      fit_id=fit_id),
                     test_y, "test")


# ========================= 02. Current Test Candidate Files =========================
def test_candidate_path(checkpoint_dir, name):
    """Return a local path for one candidate's clean held-out predictions."""
    from pathlib import Path
    from config import MODEL_ORDER
    if name not in MODEL_ORDER:
        raise ValueError("Unknown Test candidate.")
    return Path(checkpoint_dir) / "test_predictions" / f"05_{name}_test_predictions.csv"


def save_test_candidate(table, checkpoint_dir, manifest_path):
    """Keep aligned Test logits locally, with the cohort identity for later comparison."""
    from hashlib import sha256
    from pathlib import Path
    name = table.model.iloc[0]
    path = test_candidate_path(checkpoint_dir, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    saved = table.assign(cohort_signature=sha256(Path(manifest_path).read_bytes()).hexdigest())
    temporary = path.with_suffix(".tmp")
    saved.to_csv(temporary, index=False)
    temporary.replace(path)


def load_test_candidates(checkpoint_dir, manifest_path, test_y, val_tables, prior):
    """Read all current clean Test predictions, rejecting mismatched fits or cohorts."""
    import pandas as pd
    from hashlib import sha256
    from pathlib import Path
    from config import MODEL_ORDER
    from evaluation import LOGIT_COLS

    cohort = sha256(Path(manifest_path).read_bytes()).hexdigest()
    tables = {}
    for name in MODEL_ORDER:
        path = test_candidate_path(checkpoint_dir, name)
        if not path.is_file():
            raise FileNotFoundError(f"Evaluate {name} before the complete Test comparison.")
        table = pd.read_csv(path, dtype={"fit_id": str, "cohort_signature": str})
        if not table.cohort_signature.eq(cohort).all() or not table.model.eq(name).all():
            raise ValueError(f"{name}: Test cohort or candidate identity differs.")
        table = reconcile(table.drop(columns="cohort_signature"), test_y, "test")
        if name == "class_prior":
            if not np.allclose(table[LOGIT_COLS], np.log(prior.probability.to_numpy())[None, :]):
                raise ValueError("Class-prior predictions differ from Training frequencies.")
        else:
            if name in CLASSICAL_ORDER:
                model = (restore_classical(Path(checkpoint_dir) / f"{name}.joblib")
                         if name == "hog_colour_logistic" else
                         restore_extended(name, Path(checkpoint_dir) / f"{name}.joblib"))
                fit_id = model.fit_id
                del model
            else:
                fit_id, cnn_dependency = checkpoint_identity(name, Path(checkpoint_dir) / f"{name}.pt", dataset_signature=cohort)
                if name in ("vit_cnn_moments", "vit_cnn"):
                    cnn_id, _ = checkpoint_identity("cnn", Path(checkpoint_dir) / "cnn.pt", dataset_signature=cohort)
                    if cnn_dependency != cnn_id:
                        raise ValueError("Hybrid Test predictions require the original fitted CNN.")
            require_matching_fit(val_tables[name], fit_id, name)
            require_matching_fit(table, fit_id, name)
        tables[name] = table
    return tables
