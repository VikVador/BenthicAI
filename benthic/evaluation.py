r"""Metrics of a trait, from the out-of-fold predictions of its targets (benthic/data/traits.py).

- R^2: the R^2 of every modality (column) over the stations, then their mean and standard deviation
  over the modalities (one modality: no standard deviation),
- RMSE: root mean squared error over the stations and the modalities, in the unit of the target
  (share [-], index [-], log(total abundance)),
- SD: the predictive standard deviation of the model, averaged over the stations and the modalities,
- typical range: the 25th and 75th percentiles of the observed targets (stations and modalities pooled).
"""

import numpy as np
import pandas as pd


def r2_columns(true: np.ndarray, pred: np.ndarray) -> np.ndarray:
    r"""R^2 of every column, over the rows."""
    ss_res = ((true - pred) ** 2).sum(axis=0)
    ss_tot = ((true - true.mean(axis=0)) ** 2).sum(axis=0)
    return 1 - ss_res / np.where(ss_tot > 0, ss_tot, np.nan)


def trait_metrics(true: np.ndarray, pred: np.ndarray, sd: np.ndarray | None = None) -> dict:
    r"""Metrics of one trait from (n, K) observed and predicted targets (and predictive standard deviations)."""
    r2 = r2_columns(true, pred)
    low, high = np.percentile(true, [25, 75])
    return {
        "r2": float(np.nanmean(r2)),
        "r2_std": float(np.nanstd(r2)) if true.shape[1] > 1 else np.nan,
        "rmse": float(np.sqrt(((true - pred) ** 2).mean())),
        "sd": float(sd.mean()) if sd is not None else np.nan,
        "q25": float(low),
        "q75": float(high),
    }


def metrics_table(predictions: pd.DataFrame) -> pd.DataFrame:
    r"""Metrics of every model and trait from long predictions.

    Arguments:
        predictions: One row per model, trait, modality and station: model, trait, modality, station, observed,
                     predicted, sd (NaN for models without uncertainty).

    Returns:
        One row per model and trait: r2, r2_std, rmse, sd, q25, q75, and the number of stations n.
    """
    rows = []
    for (model, trait), frame in predictions.groupby(["model", "trait"], sort=False):
        wide = {
            key: frame.pivot(index="station", columns="modality", values=key)
            for key in ("observed", "predicted", "sd")
        }
        sd = None if wide["sd"].isna().all().all() else wide["sd"].values
        rows.append({
            "model": model,
            "trait": trait,
            "n": len(wide["observed"]),
            **trait_metrics(wide["observed"].values, wide["predicted"].values, sd),
        })
    return pd.DataFrame(rows)
