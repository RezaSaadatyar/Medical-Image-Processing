# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Nested label budgets, train-only probes and class relevance retrieval."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, normalize


def subset(labels, shots, seed_value):
    labels = np.asarray(labels).ravel()
    if shots < 1 or not len(labels):
        raise ValueError("Positive budget and non-empty labels required.")
    rng = np.random.default_rng(seed_value)
    return np.concatenate([rng.permutation(np.flatnonzero(labels == c))[:shots]
                           for c in np.unique(labels)])


def nested_draws(labels, budgets, seed_value):
    labels = np.asarray(labels)
    order = subset(labels, max(budgets), seed_value)
    return {k: np.concatenate([order[labels[order] == c][:k]
                               for c in np.unique(labels)]) for k in budgets}


def metrics(y, pred, *, names=("balanced_accuracy","macro_f1")):
    from sklearn.metrics import accuracy_score, precision_score, recall_score
    funcs={"accuracy":lambda:accuracy_score(y,pred),"balanced_accuracy":lambda:balanced_accuracy_score(y,pred),
           "macro_f1":lambda:f1_score(y,pred,average="macro",zero_division=0),
           "macro_precision":lambda:precision_score(y,pred,average="macro",zero_division=0),
           "macro_recall":lambda:recall_score(y,pred,average="macro",zero_division=0)}
    names=tuple(names)
    if set(names)-set(funcs) or len(set(names))!=len(names):raise ValueError("Unknown/duplicate metrics.")
    return {n:float(funcs[n]()) for n in names}


def probe(X, y, C=1., max_iter=1000, *, checkpoint=None, resume=False):
    if len(np.unique(y)) < 2 or not np.isfinite(X).all():
        raise ValueError("Probe requires finite features and at least two classes.")
    def fit():return make_pipeline(StandardScaler(), LogisticRegression(C=C,max_iter=max_iter)).fit(X,y)
    if checkpoint is None:return fit()
    import joblib,sklearn
    from pathlib import Path
    from uuid import uuid4
    path=Path(checkpoint);sig=joblib.hash((X,y,C,max_iter,sklearn.__version__))
    if resume and path.is_file():
        saved=joblib.load(path)
        if saved["signature"]!=sig:raise ValueError("Probe identity changed.")
        return saved["model"]
    model=fit();path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:joblib.dump({"signature":sig,"model":model},tmp);tmp.replace(path)
    finally:tmp.unlink(missing_ok=True)
    return model


def prototype(X, y, Q):
    classes = np.unique(y)
    X = normalize(X)
    centres = normalize(np.stack([X[y == c].mean(0) for c in classes]))
    return classes[(normalize(Q) @ centres.T).argmax(1)]


def retrieval(X, y, ids, Q, qy, qids, k=5):
    """Class relevance proxy; identical IDs cannot retrieve themselves."""
    X, Q = normalize(X), normalize(Q)
    rows = []
    for q, label, ident in zip(Q, qy, qids):
        eligible = np.flatnonzero(np.asarray(ids) != ident)
        order = eligible[np.argsort(-(X[eligible] @ q), kind="stable")]
        hit = np.asarray(y)[order] == label
        total = int(hit.sum())
        if total:
            ap = (np.cumsum(hit) / np.arange(1, len(hit)+1))[hit].sum()/total
            rows.append((hit[:k].sum()/total, float(ap)))
    if not rows:
        return {"recall_at_k": float("nan"), "map": float("nan"), "eligible_queries": 0}
    a = np.asarray(rows)
    return {"recall_at_k": float(a[:,0].mean()), "map": float(a[:,1].mean()),
            "eligible_queries": len(rows)}

