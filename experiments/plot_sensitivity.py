r"""Script to attribute the projected changes to their drivers (sensitivity and depth tests, SSP5-8.5 2090-2100).

Compares, for the main outputs, the mean change since today of the full projection (all inputs change) with
the projections where only one input group changes, the others staying at today's value (run_map.py
--delta_only; cluster/jobs/launch.sh STAGE=sensitivity). The model is not linear, so the single contributions
need not add up to the full change; their sum is printed next to it.

Depth test (STAGE=depth): the same model with the depth of the cell as a ninth input, fixed in the future. If
warming still gives the same changes, temperature carries information beyond depth; if they shrink, they were
mostly a depth gradient seen through temperature. Two rows: all inputs, and temperature only.

Reads the summaries of analyze_projections.py, writes <out>/sensitivity_attribution.png and .csv. Run from the root:
    python experiments/plot_sensitivity.py --summaries map_plots/hr_final_summary.csv map_plots/sensitivity_summary.csv
"""

import argparse
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path

OUTPUTS = [  # (output, label); total_abundance as relative change
    ("posegrp2", "Opportunists"),
    ("posegrp3", "Precocial"),
    ("sexuality_homogamy", "Homogamy"),
    ("offspring_development_lecithotrophic", "Lecithotrophic development"),
    ("substratum_depth_occupancy_0", "Lives at surface (0 cm)"),
    ("mobility_immobile", "Immobile"),
    ("dep", "Deposit feeding (dep)"),
    ("de", "Biodeposition (de)"),
    ("total_abundance", "Total abundance (%)"),
]
BASE = "HR_ECE_ssp585_2090-2100_{tag}"
DRIVERS = [  # (suffix of the map name, label); "" = full projection
    ("", "All inputs"),
    ("_depth", "All inputs, with depth"),
    ("_only_votemper", "Temperature"),
    ("_depth_only_votemper", "Temperature, with depth"),
    ("_only_votemper_mean", "  mean only"),
    ("_only_votemper_min", "  winter min only"),
    ("_only_dox", "Oxygen"),
    ("_only_sCSED", "sCSED"),
    ("_only_botfluxPOC", "POC flux"),
    ("_only_par", "Light (PAR)"),
]
SINGLE = ["Temperature", "Oxygen", "sCSED", "POC flux", "Light (PAR)"]  # together, all 8 inputs
INK, MUTED, COLOR = "#222220", "#6b6b66", "#2a78d6"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Attribution of the projected changes to their drivers.")
    parser.add_argument("--summaries", nargs="+", required=True, help="CSVs of analyze_projections.py (full, sensitivity and depth-test maps).")
    parser.add_argument("--tag", default="final", help="Tag of the maps (BASE).")
    parser.add_argument("--out", default="map_plots")
    args = parser.parse_args()

    d = pd.concat([pd.read_csv(path) for path in args.summaries])
    d["value"] = np.where(d["output"] == "total_abundance", 100 * d["relative_change"], 100 * d["change"])
    d = d.drop_duplicates(["map", "output"]).set_index(["map", "output"])["value"]
    base = BASE.format(tag=args.tag)
    drivers = [(suffix, label) for suffix, label in DRIVERS if any(m == base + suffix for m in d.index.get_level_values("map"))]
    missing = [label.strip() for suffix, label in DRIVERS if (suffix, label) not in drivers]
    if missing:
        print(f"No map for: {', '.join(missing)}\n")

    rows = [{"output": o, "driver": label.strip(), "change": d.get((base + suffix, o), np.nan)} for o, _ in OUTPUTS for suffix, label in drivers]
    table = pd.DataFrame(rows)
    table.to_csv(Path(args.out) / "sensitivity_attribution.csv", index=False)

    # Text summary: full change, single contributions and their sum
    wide = table.pivot_table(index="output", columns="driver", values="change", aggfunc="first")
    single = [s for s in SINGLE if s in wide]
    wide["Sum of single"] = wide[single].sum(axis=1, min_count=1)
    cols = ["All inputs", "Sum of single"] + [label.strip() for _, label in drivers if label.strip() != "All inputs"]
    pd.set_option("display.width", 250)
    print("Change since today, SSP5-8.5 2090-2100 (percentage points; abundance in %)")
    print(wide.loc[[o for o, _ in OUTPUTS], cols].round(1).to_string())

    # Figure: one panel per output, one bar per driver
    n, cols_fig = len(OUTPUTS), 3
    rows_fig = int(np.ceil(n / cols_fig))
    fig, axes = plt.subplots(rows_fig, cols_fig, figsize=(4.1 * cols_fig, 3.2 * rows_fig), squeeze=False)
    y = np.arange(len(drivers))
    for ax, (output, label) in zip(axes.ravel(), OUTPUTS):
        values = [table[(table["output"] == output) & (table["driver"] == lab.strip())]["change"].iloc[0] for _, lab in drivers]
        ax.barh(y, values, height=0.6, color=[MUTED if "depth" in lab else COLOR for _, lab in drivers], edgecolor="w", linewidth=0.5)
        ax.axvline(0, color=INK, lw=0.7)
        ax.axhspan(-0.5, 0.5, color="#ecebe7", zorder=0)
        ax.set_yticks(y, [lab for _, lab in drivers], fontsize=7.5)
        ax.invert_yaxis()
        ax.set_title(label, fontsize=9, loc="left", color=INK)
        ax.tick_params(axis="x", labelsize=7)
        ax.tick_params(length=0)
        ax.grid(axis="x", color="#e6e5e1", lw=0.6)
        ax.set_axisbelow(True)
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
        lim = np.nanmax(np.abs(values)) * 1.15 if np.isfinite(values).any() else 1
        ax.set_xlim(-lim, lim)
        ax.set_xlabel("%" if output == "total_abundance" else "change (percentage points)", fontsize=7, color=MUTED)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.suptitle("Which input drives the projected change? SSP5-8.5 2090-2100, HR run; each row changes one input group, "
                 "the others stay at today's value (grey: model that also sees depth, fixed)", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(Path(args.out) / "sensitivity_attribution.png", dpi=130)
    print(f"\nWritten {args.out}/sensitivity_attribution.png and .csv")
