"""Label budgets and train-only linear probes."""
import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def subset(labels, shots, seed_value):
    rng = np.random.default_rng(seed_value)
    return np.concatenate([rng.choice(np.flatnonzero(labels == c),
                           min(shots, np.sum(labels == c)), replace=False)
                           for c in np.unique(labels)])

def metrics(y, pred):
    return dict(balanced_accuracy=float(balanced_accuracy_score(y, pred)),
                macro_f1=float(f1_score(y, pred, average='macro', zero_division=0)))

def probe(X, y, C=1.):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000)).fit(X, y)

