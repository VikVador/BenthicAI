r"""Datasets."""

import numpy as np

from typing import List, Optional, Tuple


def input_groups(X: np.ndarray) -> np.ndarray:
    r"""Label stations that share exactly the same input vector.

    Stations in the same grid cell of the run have identical inputs. They must stay together
    when splitting, otherwise validation sees inputs already seen in training.

    Arguments:
        X: Input features of shape (n_samples, n_features).

    Returns:
        groups: Integer group label per station, shape (n_samples,).
    """
    # Comparing raw bytes so that rows with NaN at the same place still match
    labels = {}
    return np.array([labels.setdefault(row.tobytes(), len(labels)) for row in np.ascontiguousarray(X)])


def group_kfold(
    groups: np.ndarray,
    n_splits: int,
    seed: Optional[int] = None,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    r"""Shuffled k-fold split that keeps every group in a single fold.

    Groups are shuffled, then each group goes to the fold with the fewest stations so far,
    so folds stay balanced even with groups of different sizes. Unlike sklearn's GroupKFold
    before 1.6, a different seed gives a different split.

    Arguments:
        groups:   Group label per station, shape (n_samples,).
        n_splits: Number of folds.
        seed:     Random seed for shuffling the groups. If None, splits are random.

    Returns:
        List of n_splits (train_idx, val_idx) pairs of station indices.
    """
    unique_groups = np.unique(groups)
    if len(unique_groups) < n_splits:
        raise ValueError(f"Cannot make {n_splits} folds from {len(unique_groups)} groups.")

    rng = np.random.default_rng(seed)
    fold_of_group, fold_sizes = {}, np.zeros(n_splits, dtype=int)

    for g in rng.permutation(unique_groups):
        fold = int(np.argmin(fold_sizes))
        fold_of_group[g] = fold
        fold_sizes[fold] += int((groups == g).sum())

    fold_of_station = np.array([fold_of_group[g] for g in groups])

    return [
        (np.where(fold_of_station != k)[0], np.where(fold_of_station == k)[0])
        for k in range(n_splits)
    ]


def cv_splits(groups: np.ndarray, r_validation: int, k_validation: int, seed: Optional[int] = None) -> List[Tuple[np.ndarray, np.ndarray]]:
    r"""Repeated grouped k-fold cross-validation over all the stations.

    Stations of the same group (identical inputs) always end up in the same fold. Repetition r uses the
    seed seed + r, so the repetitions differ.

    Arguments:
        groups:       Group label per station, shape (n_samples,).
        r_validation: Number of repetitions.
        k_validation: Number of folds per repetition.
        seed:         Seed of the first repetition. If None, splits are random.

    Returns:
        List of r_validation * k_validation (train_idx, val_idx) pairs of station indices, repetition by repetition.
    """
    return [
        split
        for r in range(r_validation)
        for split in group_kfold(groups, k_validation, seed=None if seed is None else seed + r)
    ]
