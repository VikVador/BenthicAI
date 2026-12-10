r"""Script to attribute the projected changes to their drivers (sensitivity test of launch_sensitivity.sh).

Compares, for the main outputs, the mean change since today of the full projection (all inputs change,
from projections_summary.csv) with the projections where only one input group changes (from
sensitivity_summary.csv, analyze_projections.py on FOLDER_MAPS/sensitivity/*.nc). LR, delta method,
POC kept at present, SSP5-8.5 2090-2099, EC-Earth and MPI. The model is not linear, so the single
contributions need not add up to the full change; their sum is printed next to it.

With --depth_test (summary of launch_depth_test.sh), two rows are added: all inputs and temperature only
for the model that also sees depth (bathymetry instead of salinity, depth fixed in the future).

Writes map_plots/sensitivity_attribution.png and sensitivity_attribution.csv. Run from the root:
    python experiments/plot_sensitivity.py [--depth_test map_plots/depth_test_summary.csv]
"""

import argparse
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path

OUTPUTS = [  # (output, label); total_abundance as relative change
    ("substratum_depth_occupancy_0", "Lives at surface (0 cm)"),
    ("substratum_depth_occupancy_0_5", "Lives at 0-5 cm"),
    ("sediment_mixing_type_none_share", "No sediment mixing"),
    ("sediment_mixing_type_diffusion_share", "Mixing by diffusion"),
    ("mobility_immobile", "Immobile"),
    ("life_span_10_20", "Life span 10-20 y"),
    ("dep", "Deposit feeding (dep)"),
    ("de", "Biodeposition (de)"),
    ("total_abundance", "Total abundance (%)"),
]
DRIVERS = [  # (suffix of the map, label); "" = full projection
    ("", "All inputs"),
    ("_only_votemper", "Temperature"),
    ("_only_votemper_mean", "  mean only"),
    ("_only_votemper_min", "  winter min only"),
    ("_only_dox", "Oxygen"),
    ("_only_vosaline", "Salinity"),
    ("_only_sCSED", "sCSED"),
    ("_only_par", "Light (PAR)"),
]
SINGLE = ["_only_votemper", "_only_dox", "_only_vosaline", "_only_sCSED", "_only_par"]
GCMS = {"ECE": "#2a78d6", "MPI": "#e34948"}
INK, MUTED = "#222220", "#6b6b66"
BASE = "LR_{gcm}_ssp585_2090-2099_delta_pocpresent"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Attribution of the projected changes to their drivers.")
    parser.add_argument("--full", default="map_plots/projections_summary.csv")
    parser.add_argument("--sensitivity", default="map_plots/sensitivity_summary.csv")
    parser.add_argument("--depth_test", default=None, help="Summary of the depth test (launch_depth_test.sh): adds the rows of the model that also sees depth.")
    parser.add_argument("--out", default="map_plots")
    args = parser.parse_args()

    frames = [pd.read_csv(args.full), pd.read_csv(args.sensitivity)]
    if args.depth_test:
        frames.append(pd.read_csv(args.depth_test))
        DRIVERS[2:2] = [("_depthmodel", "All inputs, with depth"), ("_depthmodel_only_votemper", "Temperature, with depth")]
    d = pd.concat(frames)
    d["value"] = np.where(d["output"] == "total_abundance", 100 * d["relative_change"], 100 * d["change"])
    d = d.set_index(["map", "output"])["value"]

    rows = []
    for output, _ in OUTPUTS:
        for gcm in GCMS:
            for suffix, label in DRIVERS:
                rows.append({"output": output, "gcm": gcm, "driver": label.strip(),
                             "change": d.get((BASE.format(gcm=gcm) + suffix, output), np.nan)})
    table = pd.DataFrame(rows)
    table.to_csv(Path(args.out) / "sensitivity_attribution.csv", index=False)

    # Text summary: full change, single contributions and their sum (mean of the two climate models)
    wide = table.pivot_table(index="output", columns="driver", values="change", aggfunc="mean")
    wide["Sum of single"] = wide[["Temperature", "Oxygen", "Salinity", "sCSED", "Light (PAR)"]].sum(axis=1)
    cols = ["All inputs", "Sum of single", "Temperature"] + (["All inputs, with depth", "Temperature, with depth"] if args.depth_test else []) + ["mean only", "winter min only", "Oxygen", "Salinity", "sCSED", "Light (PAR)"]
    print("Change since today (percentage points; abundance in %), mean of EC-Earth and MPI")
    print(wide.loc[[o for o, _ in OUTPUTS], cols].round(1).to_string())

    # Figure: one panel per output, one row per driver, one bar per climate model
    n = len(OUTPUTS)
    cols_fig = 3
    rows_fig = int(np.ceil(n / cols_fig))
    fig, axes = plt.subplots(rows_fig, cols_fig, figsize=(4.1 * cols_fig, 3.0 * rows_fig), squeeze=False)
    y = np.arange(len(DRIVERS))
    for ax, (output, label) in zip(axes.ravel(), OUTPUTS):
        sub = table[table["output"] == output]
        for k, (gcm, color) in enumerate(GCMS.items()):
            values = [sub[(sub["gcm"] == gcm) & (sub["driver"] == lab.strip())]["change"].iloc[0] for _, lab in DRIVERS]
            ax.barh(y + (k - 0.5) * 0.36, values, height=0.34, color=color, label=gcm, edgecolor="w", linewidth=0.5)
        ax.axvline(0, color=INK, lw=0.7)
        ax.axhspan(-0.5, 0.5, color="#ecebe7", zorder=0)
        ax.set_yticks(y, [lab for _, lab in DRIVERS], fontsize=7.5)
        ax.invert_yaxis()
        ax.set_title(label, fontsize=9, loc="left", color=INK)
        ax.tick_params(axis="x", labelsize=7)
        ax.tick_params(length=0)
        ax.grid(axis="x", color="#e6e5e1", lw=0.6)
        ax.set_axisbelow(True)
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
        lim = np.nanmax(np.abs(sub["change"])) * 1.15
        ax.set_xlim(-lim, lim)
        ax.set_xlabel("%" if output == "total_abundance" else "change (percentage points)", fontsize=7, color=MUTED)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    axes.ravel()[0].legend(frameon=False, fontsize=7.5, loc="lower left")
    fig.suptitle("Which input drives the projected change? SSP5-8.5 2090-2099, LR bias-corrected; "
                 "each row changes one input group, the others stay at today's value", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(Path(args.out) / "sensitivity_attribution.png", dpi=130)
    print(f"\nWritten {args.out}/sensitivity_attribution.png and .csv")
