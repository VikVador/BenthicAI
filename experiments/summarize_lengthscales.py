r"""Script to summarize the lengthscales of the GP classifier logged to WandB (local wandb/ folder).

For a run group (--output of run_gp_classifier.py), reads the summary of every fold run
("<trait>/lengthscale/<feature>", short = the input is used) and prints:
    - the median lengthscale per trait and input,
    - how often each input is among the 3 shortest of a trait,
    - the 3 most used inputs per trait next to its R^2 on validation and training,
    - the ranking of the inputs across traits.
Run from the root of the repository, e.g. python experiments/summarize_lengthscales.py gpc_exp
"""

import glob
import json
import numpy as np
import pandas as pd
import sys
import yaml

SHORT = {"bathymetry": "depth", "botfluxPOC": "POC", "votemper": "T", "vosaline": "S", "mud_sand_ratio": "mud/sand"}


def short(feature: str) -> str:
    name = feature.replace("_mean", "")
    for long, abbreviation in SHORT.items():
        name = name.replace(long, abbreviation)
    return name


def read_offline(path: str) -> tuple[dict, dict]:
    r"""Config ({key: {"value": v}}, as config.yaml) and summary ({key: v}) of an offline W&B run file."""
    from wandb.proto import wandb_internal_pb2
    from wandb.sdk.internal import datastore

    store = datastore.DataStore()
    store.open_for_scan(path)
    config, summary = {}, {}
    while (data := store.scan_data()) is not None:
        record = wandb_internal_pb2.Record()
        record.ParseFromString(data)
        kind = record.WhichOneof("record_type")
        if kind == "run":
            for item in record.run.config.update:
                config[item.key] = {"value": json.loads(item.value_json)}
        elif kind == "summary":
            for item in record.summary.update:
                summary[item.key or "/".join(item.nested_key)] = json.loads(item.value_json)
    return config, summary


def load(group: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    r"""Lengthscales (run, trait, feature, ls) and classifier R^2 (run, trait, split, r2) of a group."""
    lengthscales, performance = [], []
    for folder in sorted(glob.glob("wandb/*run-*")):  # online and offline (offline-run-*) runs
        try:
            config = yaml.safe_load(open(f"{folder}/files/config.yaml"))
            summary = json.load(open(f"{folder}/files/wandb-summary.json"))
        except (OSError, ValueError):
            # Offline runs keep everything in the binary run-*.wandb file: read it locally (no upload)
            files = glob.glob(f"{folder}/run-*.wandb")
            if not files:
                continue
            config, summary = read_offline(files[0])
        if config.get("output", {}).get("value") != group or not any("/lengthscale/" in k for k in summary):
            continue
        for key, value in summary.items():
            parts = key.split("/")
            if len(parts) == 3 and parts[1] == "lengthscale":
                lengthscales.append((folder, parts[0], parts[2], value))
            if len(parts) == 3 and parts[0] == "classifier" and parts[2] in ("r2_val", "r2_train") and parts[1] != "overall":
                performance.append((folder, parts[1], parts[2], value))
    return (
        pd.DataFrame(lengthscales, columns=["run", "trait", "feature", "ls"]),
        pd.DataFrame(performance, columns=["run", "trait", "split", "r2"]),
    )


if __name__ == "__main__":
    group = sys.argv[1] if len(sys.argv) > 1 else "gpc_exp"
    ls, perf = load(group)
    if ls.empty:
        sys.exit(f"No fold run of group {group} with lengthscales in wandb/")
    print(f"{group}: {ls.run.nunique()} folds")
    pd.set_option("display.width", 250)

    median = ls.pivot_table(index="trait", columns="feature", values="ls", aggfunc="median").rename(columns=short)
    ls["rank"] = ls.groupby(["run", "trait"])["ls"].rank()
    top3 = ls.assign(top=ls["rank"] <= 3).pivot_table(index="trait", columns="feature", values="top", aggfunc="mean").rename(columns=short)
    rank = ls.pivot_table(index="trait", columns="feature", values="rank", aggfunc="median").rename(columns=short)
    r2 = perf.pivot_table(index="trait", columns="split", values="r2", aggfunc="median")
    order = r2["r2_val"].sort_values(ascending=False).index.intersection(median.index)

    print("\nMedian lengthscale (rows sorted by validation R^2):")
    print(median.loc[order].round(1).to_string())
    print("\nFraction of folds where the input is among the 3 shortest:")
    print(top3.loc[order].round(2).to_string())
    print("\nPer trait: median R^2 of the folds and the 3 most used inputs")
    for trait in order:
        top = rank.loc[trait].sort_values().index[:3]
        print(f"{trait:28s} val {r2.loc[trait, 'r2_val']:.2f} train {r2.loc[trait, 'r2_train']:.2f} | {', '.join(top)}")
    print("\nAcross traits (median rank: 1 = most used; traits_top3: traits where it is in the top 3 in at least half of the folds)")
    across = pd.DataFrame({"median_rank": rank.median(), "mean_rank": rank.mean(), "traits_top3": (top3 >= 0.5).sum(), "median_ls": median.median()})
    print(across.sort_values("mean_rank").round(2).to_string())
    print("\nCorrelation across traits of validation R^2 with the median lengthscale:",
          round(np.corrcoef(r2.loc[median.index, "r2_val"], median.median(axis=1))[0, 1], 2))
