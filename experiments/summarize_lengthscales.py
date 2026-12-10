r"""Script to summarize which inputs every trait uses, from the fitted lengthscales of a cross-validation run.

Reads <name>_lengthscales.csv and <name>_fold_traits.csv (run_gp_classifier.py) and prints:
    - the median lengthscale per trait and input (short = the trait responds strongly to the input),
    - how often each input is among the 3 shortest of a trait,
    - the 3 most used inputs per trait next to its R^2 on validation and training,
    - the ranking of the inputs across traits.
Run from the root of the repository, e.g. python experiments/summarize_lengthscales.py gpc_hr_final
"""

import numpy as np
import pandas as pd
import sys

SHORT = {"botfluxPOC": "POC", "votemper": "T", "mud_sand_ratio": "mud/sand"}


def short(feature: str) -> str:
    name = feature.replace("_mean", "")
    for long, abbreviation in SHORT.items():
        name = name.replace(long, abbreviation)
    return name


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python experiments/summarize_lengthscales.py <name>")
    name = sys.argv[1]
    ls = pd.read_csv(f"{name}_lengthscales.csv").rename(columns={"lengthscale": "ls"})
    perf = pd.read_csv(f"{name}_fold_traits.csv").query("model == 'classifier'")
    print(f"{name}: {ls.fold.nunique()} folds")
    pd.set_option("display.width", 250)

    median = ls.pivot_table(index="trait", columns="feature", values="ls", aggfunc="median").rename(columns=short)
    ls["rank"] = ls.groupby(["fold", "trait"])["ls"].rank()
    top3 = ls.assign(top=ls["rank"] <= 3).pivot_table(index="trait", columns="feature", values="top", aggfunc="mean").rename(columns=short)
    rank = ls.pivot_table(index="trait", columns="feature", values="rank", aggfunc="median").rename(columns=short)
    r2 = perf.groupby("trait")[["r2_val", "r2_train"]].median()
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
