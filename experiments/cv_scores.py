r"""Script to score a cross-validation run from its per-station predictions: R^2 and RMSE per trait.

Reads <name>_predictions.csv (run_gp_classifier.py: out-of-fold prediction of every validation station,
model, repetition and fold) and computes, per model and trait, the same scores as the logs:
    - R^2: the R^2 of every modality (1 - SS_res / SS_tot over the stations), then their plain mean (trait_r2),
    - R^2 pooled: SS_res and SS_tot summed over the stations and the modalities of the trait (block_r2),
    - RMSE = sqrt(mean squared error over the stations and the modalities of the trait),
pooled per repetition (every station once), then averaged over the repetitions. The RMSE is in the unit of
the trait: shares (0-1) for proportion and effect traits (effect traits as shares, <modality>_share), the
scaled index (0-1) for de, mi, ir, dep, and the unit of the data for total abundance. Also per output.

Run from the root of the repository:
    python experiments/cv_scores.py gpc_hr_cv7 [-o gpc_hr_cv7_scores.csv]
"""

import argparse
import numpy as np
import pandas as pd

# isort: split
from benthic.data.const import OUTPUT_EFFECT_GROUPS, OUTPUT_INDEPENDENT_VARIABLES, OUTPUT_PROPORTION_GROUPS

TRAITS = {
    **OUTPUT_PROPORTION_GROUPS,
    **{trait: [f"{m}_share" for m in modalities] for trait, modalities in OUTPUT_EFFECT_GROUPS.items()},
    **{v: [v] for v in OUTPUT_INDEPENDENT_VARIABLES},
    "total_abundance": ["total_abundance"],
}


def scores(frame: pd.DataFrame) -> pd.Series:
    r"""R^2 (mean over the modalities), pooled R^2 and RMSE of one model, repetition and set of outputs (rows: station x output)."""
    error = frame["predicted"] - frame["observed"]
    deviation = frame["observed"] - frame.groupby("output")["observed"].transform("mean")
    per_output = (error ** 2).groupby(frame["output"]).sum() / (deviation ** 2).groupby(frame["output"]).sum()
    return pd.Series({"r2": float(np.nanmean(1 - per_output.replace(np.inf, np.nan))),
                      "r2_pooled": 1 - (error ** 2).sum() / (deviation ** 2).sum(),
                      "rmse": np.sqrt((error ** 2).mean()), "sd": np.sqrt((deviation ** 2).mean())})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="R^2 and RMSE per trait from <name>_predictions.csv.")
    parser.add_argument("name", help="Run name (-o of run_gp_classifier.py).")
    parser.add_argument("--output", "-o", default=None, help="CSV of the per-trait scores (default <name>_scores.csv).")
    args = parser.parse_args()

    predictions = pd.read_csv(f"{args.name}_predictions.csv")
    rows = []
    for trait, outputs in TRAITS.items():
        subset = predictions[predictions["output"].isin(outputs)]
        if subset.empty:
            continue
        per_repetition = subset.groupby(["model", "repetition"]).apply(scores, include_groups=False)
        for model, values in per_repetition.groupby(level="model"):
            rows.append({"trait": trait, "model": model, **values.mean().to_dict()})
    table = pd.DataFrame(rows)
    table.to_csv(args.output or f"{args.name}_scores.csv", index=False)

    pd.set_option("display.width", 200)
    wide = table.pivot(index="trait", columns="model", values=["r2", "r2_pooled", "rmse"]).round(3)
    wide[("sd", "data")] = table.groupby("trait")["sd"].first().round(3)
    print("Per trait, per repetition then averaged (R^2 = mean over the modalities; RMSE in the unit of the trait; sd = spread of the data):")
    print(wide.sort_values(("r2", "classifier") if ("r2", "classifier") in wide else wide.columns[0]).to_string())

    per_output = pd.concat({
        output: frame.groupby(["model", "repetition"]).apply(scores, include_groups=False).groupby(level="model").mean()
        for output, frame in predictions.groupby("output")
    }, names=["output"])
    per_output.round(4).to_csv(f"{args.output or args.name + '_scores.csv'}".replace(".csv", "_outputs.csv"))
    print(f"\nWritten {args.output or args.name + '_scores.csv'} and the per-output scores (_outputs.csv)")
