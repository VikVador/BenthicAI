r"""Metrics of the cross-validation and the noise ceiling.

A trait is scored as a block of columns (its modalities): effect traits as shares of the station total,
the total itself (total_abundance) as its own block, and every index on its own. The R^2 of a trait is the
plain mean of the R^2 of its modalities, each computed between the observed and predicted values over the
stations (trait_r2). The pooled R^2 (block_r2: squared errors and deviations summed over the stations and the
modalities, a Brier skill score for a composition, where modalities weigh by their variance) is kept as a
secondary score, r2_pooled.
"""

import numpy as np
import pandas as pd

# isort: split
from benthic.data.const import (
    DATASET_OUTPUT_VARIABLES,
    OUTPUT_EFFECT_GROUPS,
    OUTPUT_INDEPENDENT_VARIABLES,
    OUTPUT_PROPORTION_GROUPS,
)

INDEX = {name: i for i, name in enumerate(DATASET_OUTPUT_VARIABLES)}


def trait_blocks(y: np.ndarray) -> dict:
    r"""One block of columns per trait, for any leading dimensions.

    Effect groups are divided by the station total (mean of their sums), which becomes its own block
    (total_abundance), so predictions of a model that does not respect the constraints can be scored too.
    """
    sums = np.stack([y[..., [INDEX[m] for m in mods]].sum(axis=-1) for mods in OUTPUT_EFFECT_GROUPS.values()])
    total = sums.mean(axis=0)

    blocks = {name: y[..., [INDEX[m] for m in mods]] for name, mods in OUTPUT_PROPORTION_GROUPS.items()}
    blocks |= {name: y[..., [INDEX[m] for m in mods]] / total[..., None] for name, mods in OUTPUT_EFFECT_GROUPS.items()}
    blocks["total_abundance"] = total[..., None]
    blocks |= {v: y[..., [INDEX[v]]] for v in OUTPUT_INDEPENDENT_VARIABLES}
    return blocks


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    r"""R^2 of every column."""
    ss_res = np.sum((y_true - y_pred) ** 2, axis=0)
    ss_tot = np.sum((y_true - y_true.mean(axis=0, keepdims=True)) ** 2, axis=0)
    return 1 - ss_res / ss_tot


def trait_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    r"""R^2 of a trait: plain mean over its modalities (columns) of the R^2 of each modality."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(np.nanmean(np.where(np.isfinite(r := r2_score(y_true, y_pred)), r, np.nan)))


def block_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    r"""Pooled R^2 of a block of columns, squared errors and deviations summed over the columns."""
    ss_res = ((y_true - y_pred) ** 2).sum()
    ss_tot = ((y_true - y_true.mean(axis=0)) ** 2).sum()
    return 1 - ss_res / ss_tot


def crps(samples: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    r"""Sample CRPS, E|X - y| - E|X - X'| / 2, with samples on axis 0. Lower is better."""
    S = samples.shape[0]
    weights = (2 * np.arange(1, S + 1) - S - 1).reshape((S,) + (1,) * y_true.ndim)
    spread = 2 * (weights * np.sort(samples, axis=0)).sum(axis=0) / S**2
    return np.abs(samples - y_true).mean(axis=0) - spread / 2


def evaluate(samples: np.ndarray, y_true: np.ndarray) -> dict:
    r"""Everything needed for the metrics of one fold, from samples (S, n, n_outputs) on the original scale."""
    blocks_samples, blocks_true = trait_blocks(samples), trait_blocks(y_true)
    low, high = np.percentile(samples, [5, 95], axis=0)
    return {
        "y_true": y_true,
        "y_pred": samples.mean(axis=0),
        "inside": (y_true >= low) & (y_true <= high),
        "width": high - low,
        "crps": crps(samples, y_true),
        "blocks_true": blocks_true,
        "blocks_pred": {name: b.mean(axis=0) for name, b in blocks_samples.items()},
    }


def pooled_metrics(folds: list) -> tuple[pd.DataFrame, pd.DataFrame]:
    r"""Per-output and per-trait metrics of several folds (outputs of evaluate), pooled together.

    Per output: R^2, coverage of the 90% interval, CRPS (raw and divided by the std of the data) and the
    width of the 90% interval divided by the std of the data (3.29 = no knowledge). Per trait: r2, the mean of
    the R^2 of its modalities (effect traits as shares), and r2_pooled (block_r2).
    """
    cat = lambda key: np.concatenate([f[key] for f in folds])
    y_true = cat("y_true")
    outputs = pd.DataFrame(
        {
            "r2": r2_score(y_true, cat("y_pred")),
            "coverage90": cat("inside").mean(axis=0),
            "crps": cat("crps").mean(axis=0),
            "crps_norm": cat("crps").mean(axis=0) / y_true.std(axis=0),
            "width90_norm": cat("width").mean(axis=0) / y_true.std(axis=0),
        },
        index=pd.Index(DATASET_OUTPUT_VARIABLES, name="output"),
    )
    names = list(folds[0]["blocks_true"])
    true = {name: np.concatenate([f["blocks_true"][name] for f in folds]) for name in names}
    pred = {name: np.concatenate([f["blocks_pred"][name] for f in folds]) for name in names}
    traits = pd.DataFrame(
        {"r2": [trait_r2(true[n], pred[n]) for n in names], "r2_pooled": [block_r2(true[n], pred[n]) for n in names]},
        index=pd.Index(names, name="trait"),
    )
    return outputs, traits


def station_predictions(samples: np.ndarray, y_true: np.ndarray, stations: np.ndarray, coords: np.ndarray) -> pd.DataFrame:
    r"""Prediction of every station and output, in long format.

    Besides the 55 outputs, adds what the maps show: total_abundance (sum of the first effect group) and
    the effect modalities as shares (<modality>_share = count / total).

    Arguments:
        samples:  (S, n, n_outputs) predictive samples of the n stations, noise of the data included.
        y_true:   (n, n_outputs) observed outputs.
        stations: (n,) index of the stations in the dataset.
        coords:   (n, 3) lat, lon, depth of the stations.

    Returns:
        One row per station and output: station, lat, lon, depth, output, observed, predicted (mean), q05, q95.
    """

    def derived(values: np.ndarray) -> dict:
        total = values[..., [INDEX[m] for m in next(iter(OUTPUT_EFFECT_GROUPS.values()))]].sum(axis=-1)
        fields = {name: values[..., INDEX[name]] for name in DATASET_OUTPUT_VARIABLES}
        fields["total_abundance"] = total
        for modalities in OUTPUT_EFFECT_GROUPS.values():
            for m in modalities:
                fields[f"{m}_share"] = values[..., INDEX[m]] / np.where(total > 0, total, np.nan)
        return fields

    observed, predicted = derived(y_true), derived(samples)
    frames = []
    for name in observed:
        low, high = np.nanpercentile(predicted[name], [5, 95], axis=0)
        frames.append(pd.DataFrame({
            "station": stations, "lat": coords[:, 0], "lon": coords[:, 1], "depth": coords[:, 2], "output": name,
            "observed": observed[name], "predicted": np.nanmean(predicted[name], axis=0), "q05": low, "q95": high,
        }))
    return pd.concat(frames, ignore_index=True)


def noise_ceiling(y: np.ndarray, groups: np.ndarray, blocks: dict | None = None, num_bootstrap: int = 1000, seed: int = 0) -> dict:
    r"""Best R^2 reachable from the inputs, estimated from the stations sharing their inputs.

    Stations of a group share the same inputs, so any model gives them the same prediction. Their spread
    around the group mean is noise that no model can explain. Assuming this noise is the same everywhere,
    the ceiling is R^2_max = 1 - var_within / var_total, with var_within pooled over the groups of at least
    2 stations, var_within = sum_g sum_i (y_gi - mean_g)^2 / sum_g (n_g - 1). With blocks, the variances of
    the columns of a block are summed, giving one ceiling per block.

    Arguments:
        y:             Outputs (n_samples, n_outputs).
        groups:        Group label per station (n_samples,).
        blocks:        Optional {name: list of column indices}. If None, one ceiling per column.
        num_bootstrap: Bootstrap resamples over the groups, for the 90% interval.
        seed:          Seed of the bootstrap.

    Returns:
        sd_ratio = sqrt(var_within / var_total), r2_max (clipped at 0), its bootstrap 5th and 95th
        percentiles r2_max_low and r2_max_high, and num_groups / num_stations of the replicated groups.
    """
    unique_groups, inverse = np.unique(groups, return_inverse=True)
    members = [np.where(inverse == i)[0] for i in range(len(unique_groups))]
    if blocks is None:
        blocks = {j: [j] for j in range(y.shape[1])}

    def ratio(chosen: list) -> np.ndarray:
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

    # Bootstrap over groups (not stations), since the stations of a group are not independent
    rng = np.random.default_rng(seed)
    boot = np.stack([np.clip(1 - ratio(list(rng.choice(all_groups, size=len(all_groups)))), 0, None) for _ in range(num_bootstrap)])

    replicated = [m for m in members if len(m) > 1]
    return {
        "sd_ratio": np.sqrt(noise_ratio),
        "r2_max": np.clip(1 - noise_ratio, 0, None),
        "r2_max_low": np.nanpercentile(boot, 5, axis=0),
        "r2_max_high": np.nanpercentile(boot, 95, axis=0),
        "num_groups": len(replicated),
        "num_stations": sum(len(m) for m in replicated),
    }
