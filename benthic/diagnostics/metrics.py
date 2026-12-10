r"""A collection of metrics for evaluating models."""

import numpy as np


def bias(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    r"""Calculate the bias between true and predicted values."""
    return y_pred - y_true


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    r"""Calculate the R^2 score between true and predicted values."""
    ss_res = np.sum((y_true - y_pred) ** 2, axis=0)
    y_true_mean = np.mean(y_true, axis=0, keepdims=True)
    ss_tot = np.sum((y_true - y_true_mean) ** 2, axis=0)
    return 1 - ss_res / ss_tot


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    r"""Calculate the RMSE between true and predicted values."""
    return np.sqrt((y_true - y_pred) ** 2)



def noise_ceiling(
    y: np.ndarray,
    groups: np.ndarray,
    blocks: dict | None = None,
    num_bootstrap: int = 1000,
    seed: int = 0,
) -> dict:
    r"""Best R^2 reachable from the inputs, estimated from stations with identical inputs.

    Stations of a group share the same input, so any model gives them the same prediction.
    Their spread around the group mean is noise that no model can explain. Assuming this
    noise is the same everywhere, the ceiling is

        R^2_max = 1 - var_within / var_total

    where var_within is pooled over the groups with at least 2 stations:

        var_within = Σ_g Σ_i (y_gi - ȳ_g)² / Σ_g (n_g - 1)

    With blocks, every block of columns (e.g. the modalities of one trait) is treated as a
    vector and its variances are summed (trace of the covariance), giving one ceiling per block:

        R^2_max(block) = 1 - Σ_j var_within_j / Σ_j var_total_j

    Arguments:
        y:             Outputs of shape (n_samples, n_outputs).
        groups:        Group label per station, shape (n_samples,).
        blocks:        Optional {name: list of column indices}. If None, one ceiling per column.
        num_bootstrap: Number of bootstrap resamples over groups for the 90% interval.
        seed:          Random seed of the bootstrap.

    Returns:
        A dictionary of arrays of shape (n_outputs,) or (n_blocks,) with
            sd_ratio:    sqrt(var_within / var_total).
            r2_max:      Ceiling on R^2, clipped at 0.
            r2_max_low:  5th percentile of the bootstrap ceiling.
            r2_max_high: 95th percentile of the bootstrap ceiling.
        and num_groups / num_stations, the multi-station groups used for var_within.
    """
    unique_groups, inverse = np.unique(groups, return_inverse=True)
    members = [np.where(inverse == i)[0] for i in range(len(unique_groups))]

    if blocks is None:
        blocks = {j: [j] for j in range(y.shape[1])}

    def ratio(chosen: list) -> np.ndarray:
        r"""var_within / var_total per block, on the chosen groups."""
        stations = np.concatenate([members[i] for i in chosen])
        replicated = [members[i] for i in chosen if len(members[i]) > 1]
        ss_within = sum(((y[m] - y[m].mean(axis=0)) ** 2).sum(axis=0) for m in replicated)
        var_within = ss_within / sum(len(m) - 1 for m in replicated)
        var_total = y[stations].var(axis=0, ddof=1)

        within = np.array([var_within[cols].sum() for cols in blocks.values()])
        total = np.array([var_total[cols].sum() for cols in blocks.values()])
        return within / np.where(total > 0, total, np.nan)

    all_groups = np.arange(len(members))
    noise_ratio = ratio(list(all_groups))

    # Bootstrap over groups (not stations), since stations of a group are not independent
    rng = np.random.default_rng(seed)
    boot = np.stack([
        np.clip(1 - ratio(list(rng.choice(all_groups, size=len(all_groups)))), 0, None)
        for _ in range(num_bootstrap)
    ])

    replicated = [m for m in members if len(m) > 1]
    return {
        "sd_ratio":     np.sqrt(noise_ratio),
        "r2_max":       np.clip(1 - noise_ratio, 0, None),
        "r2_max_low":   np.nanpercentile(boot, 5, axis=0),
        "r2_max_high":  np.nanpercentile(boot, 95, axis=0),
        "num_groups":   len(replicated),
        "num_stations": sum(len(m) for m in replicated),
    }
