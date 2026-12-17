r"""Script to build the decadal input features of the HR run, with their year-to-year uncertainty.

For every scenario and period of the HR run (FOLDER_HR_RUNS, HR_PERIODS of benthic/config), reads the
daily bottom fields (data_daily_<period>.nc) and computes, at every wet cell, for every year of the
period (11 calendar years):
    - <short>_mean, <short>_std, <short>_min: mean, standard deviation and minimum of the daily values
      over the year, for every variable of RUN_VARIABLES,
    - hypoxia_days: number of days with bottom oxygen below HYPOXIA_THRESHOLD (62.5 mmol/m3),
    - hypoxia_days_log1p: log(1 + hypoxia_days) of every year (skewed: from 0 to 365 days a year).
Every feature is then stored as its value, the mean over the years, and <feature>_sigma, the standard
deviation over the years (ddof=1): the year-to-year variability of the decadal value. The run is a free
climate run, so its years cannot be matched with the years when the stations were sampled.

Checks against the files of the run (printed, nothing is taken from them):
    - hypoxia days per year vs the sum of DOX_bottom_hypoxia_days of data_monthly_<period>.nc,
    - mean of every variable vs <variable>_overall_mean of decadal_stats/stats_month_<period>.nc (mean of the
      monthly means, so slightly different from the mean of the days: months have different lengths).

Output: FOLDER_RUN_FEATURES/<scenario>_<period>.nc, one Slurm job (dawgz) per scenario and period, about 1 min per
variable. From the root of the repository (the outputs are already in FOLDER_RUN_FEATURES):
    python experiments/inputs/build_run_features.py [--scenarios ECE_hist ...]
"""

import argparse
import numpy as np
import pandas as pd
import time
import xarray as xr

from dawgz import job, schedule

# isort: split
from benthic.config import FOLDER_HR_RUNS, FOLDER_RUN_FEATURES, HR_PERIODS
from benthic.data.climate import HYPOXIA_THRESHOLD, RUN_STATS, RUN_VARIABLES


def yearly(values: np.ndarray, years: np.ndarray, function) -> np.ndarray:
    r"""function applied to the days of every year: (days, cells) -> (years, cells)."""
    return np.stack([function(values[years == y]) for y in np.unique(years)])


def build(scenario: str, period: str, variables: dict = RUN_VARIABLES) -> xr.Dataset:
    folder = FOLDER_HR_RUNS / scenario
    ds = xr.open_dataset(folder / f"data_daily_{period}.nc")
    shape = ds.nav_lat.shape
    years = pd.DatetimeIndex(ds.time_counter.values).year.values
    counts = pd.Series(years).value_counts().sort_index()
    print(
        f"{scenario} {period}: {len(years)} days, {len(counts)} years {counts.index.min()}-{counts.index.max()} "
        f"({counts.min()}-{counts.max()} days a year)",
        flush=True,
    )
    # A few days may be missing (the ssp585 files end on Dec 30): accepted up to 5 a year, and listed
    first, last = counts.index.min(), counts.index.max()
    missing = pd.date_range(f"{first}-01-01", f"{last}-12-31", freq="D").difference(
        pd.DatetimeIndex(ds.time_counter.values).normalize()
    )
    if len(missing):
        print(f"  missing days: {', '.join(str(d.date()) for d in missing)}", flush=True)
    if len(counts) < 10 or counts.min() < 360:
        raise ValueError(f"Incomplete years in {folder}: {counts.to_dict()}")

    lat = ds.nav_lat.values.ravel()
    dox = ds["DOX_bottom"].values.reshape(len(years), -1)
    wet = np.isfinite(dox).all(axis=0) & (lat > 0)
    cells = np.where(wet)[0]
    print(f"  {len(cells)} wet cells", flush=True)

    fields = {}

    def store(name: str, per_year: np.ndarray):
        for suffix, values in (
            ("", per_year.mean(axis=0)),
            ("_sigma", per_year.std(axis=0, ddof=1)),
        ):
            array = np.full(wet.size, np.nan, dtype=np.float32)
            array[cells] = values
            fields[name + suffix] = (("y", "x"), array.reshape(shape))

    functions = {
        "mean": lambda v: v.mean(axis=0),
        "std": lambda v: v.std(axis=0),
        "min": lambda v: v.min(axis=0),
    }
    stats_month = xr.open_dataset(folder / "decadal_stats" / f"stats_month_{period}.nc")
    for short, variable in variables.items():
        start = time.time()
        values = dox if variable == "DOX_bottom" else ds[variable].values.reshape(len(years), -1)
        values = values[:, cells].astype(np.float64)
        for stat in RUN_STATS:
            store(f"{short}_{stat}", yearly(values, years, functions[stat]))
        # Check: mean over the years of the yearly means vs the mean of the monthly means of the colleague's file
        if f"{variable}_overall_mean" not in stats_month:
            print(
                f"  {short:10s} ({time.time() - start:.0f} s)  no {variable}_overall_mean in stats_month: not checked",
                flush=True,
            )
            continue
        reference = stats_month[f"{variable}_overall_mean"].values.ravel()[cells]
        mine = fields[f"{short}_mean"][1].ravel()[cells]
        scale = np.nanstd(reference) if np.nanstd(reference) > 0 else 1.0
        print(
            f"  {short:10s} ({time.time() - start:.0f} s)  |mean - overall_mean of stats_month| / spread: "
            f"median {np.nanmedian(np.abs(mine - reference)) / scale:.1e}, max {np.nanmax(np.abs(mine - reference)) / scale:.1e}",
            flush=True,
        )
        if short == "dox":
            hypoxic = yearly(values < HYPOXIA_THRESHOLD, years, lambda v: v.sum(axis=0)).astype(
                np.float64
            )
            store("hypoxia_days", hypoxic)
            store("hypoxia_days_log1p", np.log1p(hypoxic))
            # Check against DOX_bottom_hypoxia_days of the monthly file, summed over every year
            monthly = xr.open_dataset(folder / f"data_monthly_{period}.nc")
            month_years = pd.DatetimeIndex(monthly.time_counter.values).year.values
            theirs = yearly(
                monthly["DOX_bottom_hypoxia_days"].values.reshape(len(month_years), -1)[:, cells],
                month_years,
                lambda v: v.sum(axis=0),
            )
            difference = np.abs(theirs - hypoxic)
            print(
                f"  hypoxia days a year vs data_monthly: identical in {np.mean(difference == 0):.1%} of (cell, year), "
                f"max difference {np.nanmax(difference):.0f} days",
                flush=True,
            )

    out = xr.Dataset(
        {**fields, "wet": (("y", "x"), wet.reshape(shape).astype(np.int8))},
        coords={"nav_lat": ds.nav_lat, "nav_lon": ds.nav_lon, "deptht": ds.deptht},
    )
    out.attrs.update(
        source=str(folder / f"data_daily_{period}.nc"),
        years=f"{counts.index.min()}-{counts.index.max()}",
        description="Value: mean over the years of the yearly statistic of the daily bottom values; "
        "<feature>_sigma: standard deviation over the years (ddof=1).",
        hypoxia_threshold_mmolO2_m3=HYPOXIA_THRESHOLD,
    )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Decadal input features of the HR run with their year-to-year sigma."
    )
    parser.add_argument(
        "--scenarios", nargs="+", default=list(HR_PERIODS), choices=list(HR_PERIODS)
    )
    parser.add_argument("--partition", type=str, default="batch")
    parser.add_argument("--account", type=str, default="bsmfc")
    args = parser.parse_args()

    FOLDER_RUN_FEATURES.mkdir(parents=True, exist_ok=True)
    periods = [(s, p) for s in args.scenarios for p in HR_PERIODS[s]]

    @job(
        name="features",
        array=len(periods),
        cpus=1,
        ram="64GB",
        time="02:00:00",
        account=args.account,
        partition=args.partition,
    )
    def features(n: int) -> None:
        scenario, period = periods[n]
        path = FOLDER_RUN_FEATURES / f"{scenario}_{period}.nc"
        build(scenario, period).to_netcdf(path)
        print(f"Written {path}", flush=True)

    schedule(features, name="FEATURES", backend="slurm", export="ALL")
