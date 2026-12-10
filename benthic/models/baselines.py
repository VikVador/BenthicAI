r"""Reference models (scikit-learn), one per trait, predicting the targets of benthic/data/traits.py.

    - linear: compositions and indices by a multinomial logistic regression on soft labels (every station is
      repeated once per modality, with the modality as label and its share as weight, so the loss is the
      cross-entropy N sum_k p_k log q_k); log(total) by a ridge regression. Inputs standardized.
      Hyperparameter: the inverse regularization C (or the ridge alpha = 1 / C).
    - forest: a multi-output random forest regression of the shares (a mean of shares stays a composition),
      of the index, or of log(total). Hyperparameters: min_samples_leaf and max_features.

The hyperparameters are chosen by the inner cross-validation (experiments/training/train.py).
"""

import numpy as np

from itertools import product
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge

# isort: split
from benthic.data.tools import Statistics
from benthic.data.traits import KIND

GRIDS = {
    "linear": [{"C": c} for c in (0.01, 0.1, 1.0, 10.0, 100.0)],
    "forest": [
        {"min_samples_leaf": leaf, "max_features": features}
        for leaf, features in product((1, 3, 5, 10), (1.0, 0.5, 0.25))
    ],
}


def soft_logistic(X: np.ndarray, p: np.ndarray, C: float) -> LogisticRegression:
    r"""Logistic regression on soft labels p (n, K), by repeating every station once per modality."""
    n, K = p.shape
    labels = np.tile(np.arange(K), n)
    weights = p.ravel()
    keep = weights > 0
    model = LogisticRegression(C=C, max_iter=5000)
    model.fit(np.repeat(X, K, axis=0)[keep], labels[keep], sample_weight=weights[keep])
    model.num_modalities = K
    return model


def soft_logistic_predict(model: LogisticRegression, X: np.ndarray) -> np.ndarray:
    r"""Shares (m, K) of a soft_logistic model; a modality never seen in training gets 0."""
    q = np.zeros((len(X), model.num_modalities))
    q[:, model.classes_] = model.predict_proba(X)
    return q


def fit(name: str, trait: str, X: np.ndarray, t: np.ndarray, params: dict, seed: int = 0):
    r"""Fit the reference model name ("linear" or "forest") on the targets t (n, K) of a trait."""
    stats = Statistics().fit(X)
    Xs = stats.standardize(X)
    if name == "linear":
        if KIND[trait] == "composition":
            model = soft_logistic(Xs, t, params["C"])
        elif KIND[trait] == "index":
            model = soft_logistic(Xs, np.concatenate([t, 1 - t], axis=1), params["C"])
        else:
            model = Ridge(alpha=1.0 / params["C"]).fit(Xs, t)
    elif name == "forest":
        model = RandomForestRegressor(n_estimators=200, random_state=seed, n_jobs=1, **params)
        model.fit(Xs, t if t.shape[1] > 1 else t.ravel())
    else:
        raise ValueError(f"Unknown reference model {name}")
    return name, trait, stats, model


def predict_sd(fitted: tuple, X: np.ndarray) -> np.ndarray | None:
    r"""Spread (m, K) of the predictions of the trees of a forest ; None for linear."""
    name, trait, stats, model = fitted
    if name != "forest":
        return None
    Xs = stats.standardize(X)
    trees = np.stack([tree.predict(Xs).reshape(len(X), -1) for tree in model.estimators_])
    return trees.std(axis=0)


def predict(fitted: tuple, X: np.ndarray) -> np.ndarray:
    r"""Prediction (m, K) of the targets of a trait by a model of fit."""
    name, trait, stats, model = fitted
    Xs = stats.standardize(X)
    if name == "linear" and KIND[trait] != "total":
        q = soft_logistic_predict(model, Xs)
        return q if KIND[trait] == "composition" else q[:, :1]
    return model.predict(Xs).reshape(len(X), -1)
