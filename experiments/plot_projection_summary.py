r"""Script to summarize projections_summary.csv (from analyze_projections.py) in two figures.

--resolution LR (default): the bias-corrected LR maps with POC kept at today's value (*_delta_pocpresent),
EC-Earth and MPI. --resolution HR: the raw HR maps (*_raw, EC-Earth only), compared with today's hindcast map;
the figures get the suffix _HR. --resolution HR_trainrun: the HR maps of the classifier trained
on the present of the HR run (*_trainrun, launch_hr_run.sh), suffix _HR_trainrun.
Effect traits are shown as shares (the counts mix share and abundance); abundance is shown apart, in %.

1. projection_heatmap.png: mean change since today (percentage points) of every modality (rows,
   grouped by trait) in every scenario, period and climate model (columns). Cells are labelled when
   |change| >= --label_min; a dot marks a confident change (more than half of the cells with
   p_increase > 0.9 or < 0.1). Bottom row: abundance, relative change in %.
2. projection_top_changes.png: the --top modalities that change the most under SSP5-8.5 2090
   (mean of EC-Earth and MPI): present share -> future share, one arrow per climate model.

Run from the root of the repository:
    python experiments/plot_projection_summary.py [--resolution HR]
"""

import argparse
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from pathlib import Path

SETS = {  # resolution: (prefix, suffix, end of century, climate models, cells, description)
    "LR": ("LR_", "_delta_pocpresent", "2090-2099", ["ECE", "MPI"], 377, "LR bias-corrected"),
    "HR": ("HR_", "_raw", "2090-2100", ["ECE"], 14613, "HR raw, vs today's hindcast map"),
    "HR_trainrun": ("HR_", "_trainrun", "2090-2100", ["ECE"], 14613, "HR, trained on the run's present (ECE_hist)"),
}
COLORS = {"ECE": "#2a78d6", "MPI": "#e34948"}
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_red", ["#2a78d6", "#f0efec", "#e34948"])
INK, MUTED = "#222220", "#6b6b66"


def load(path: str, prefix: str, suffix: str) -> pd.DataFrame:
    d = pd.read_csv(path)
    d = d[d["map"].str.startswith(prefix) & d["map"].str.endswith(suffix)].copy()
    parts = d["map"].str.split("_", expand=True)
    d["gcm"], d["scenario"], d["period"] = parts[1], parts[2], parts[3]
    d["confident"] = d["up"] + d["down"]
    return d


def is_shown(output: str, trait: str) -> bool:
    r"""Proportions, independent indices and effect shares; not the effect counts nor abundance."""
    effect = trait in ("endo_bioconstruction_type", "endo_bioconstruction_depth", "sediment_mixing_type", "ventilation_pumping")
    return output != "total_abundance" and (output.endswith("_share") or not effect)


def short(output: str, trait: str) -> str:
    name = output.removesuffix("_share")
    name = name[len(trait) + 1:] if name.startswith(trait + "_") else name
    return name.replace("_", " ") or trait


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Synthetic figures of the projected changes.")
    parser.add_argument("--summary", default="map_plots/projections_summary.csv")
    parser.add_argument("--out", default="map_plots")
    parser.add_argument("--label_min", type=float, default=0.03, help="Smallest |change| written in a cell.")
    parser.add_argument("--top", type=int, default=12, help="Modalities in the top-changes figure.")
    parser.add_argument("--resolution", default="LR", choices=list(SETS))
    parser.add_argument("--suffix", default=None, help="With --resolution HR_trainrun: suffix of the map names instead of trainrun (e.g. sigma for HR_ECE_*_sigma.nc of run_map_hr.py).")
    args = parser.parse_args()
    out = Path(args.out)
    prefix, suffix, END, GCMS, n_cells, description = SETS[args.resolution]
    tag = "" if args.resolution == "LR" else f"_{args.resolution}"
    if args.suffix:
        suffix, tag = f"_{args.suffix}", f"_HR_{args.suffix}"
        description = f"HR, trained on the run's present (ECE_hist), {args.suffix}"
    COLUMNS = [("ssp126", "2040-2050"), ("ssp126", END), ("ssp585", "2040-2050"), ("ssp585", END)]
    d = load(args.summary, prefix, suffix)
    columns = [(s, p, g) for s, p in COLUMNS for g in GCMS]

    # ---------- 1. Heatmap ----------
    shares = d[[is_shown(o, t) for o, t in zip(d["output"], d["trait"])]]
    change = shares.pivot_table(index=["trait", "output"], columns=["scenario", "period", "gcm"], values="change")[columns]
    confident = shares.pivot_table(index=["trait", "output"], columns=["scenario", "period", "gcm"], values="confident")[columns]
    # Traits ordered by their largest change under SSP5-8.5 2090, modalities kept in their natural order
    strongest = change.abs().max(axis=1).groupby(level="trait").max().sort_values(ascending=False)
    order = [(t, o) for t in strongest.index for o in shares[shares["trait"] == t]["output"].drop_duplicates()]
    change, confident = change.loc[order], confident.loc[order]
    abundance = d[d["output"] == "total_abundance"].pivot_table(columns=["scenario", "period", "gcm"], values="relative_change")[columns]

    n = len(change)
    fig = plt.figure(figsize=(3.4 + 0.65 * len(columns), 0.24 * n + 2.4))
    grid = fig.add_gridspec(2, 2, height_ratios=[n, 1.2], width_ratios=[40, 1], hspace=0.08, wspace=0.04)
    ax, ax_a = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[1, 0])
    vmax = np.nanmax(np.abs(change.values))
    im = ax.imshow(change.values, cmap=DIVERGING, norm=TwoSlopeNorm(0, -vmax, vmax), aspect="auto")
    for i in range(n):
        for j in range(len(columns)):
            v = change.values[i, j]
            if abs(v) >= args.label_min:
                ax.text(j, i, f"{100 * v:+.0f}", ha="center", va="center", fontsize=6.5, color=INK)
            if confident.values[i, j] > 0.5:
                ax.plot(j + 0.38, i - 0.3, "o", ms=2.2, color=INK)
    # Trait separators and names
    traits = change.index.get_level_values("trait")
    starts = [i for i in range(n) if i == 0 or traits[i] != traits[i - 1]]
    for s in starts[1:]:
        ax.axhline(s - 0.5, color="w", lw=2)
    ax.set_yticks(range(n), [short(o, t) for t, o in change.index], fontsize=7)
    for k, s in enumerate(starts):
        end = starts[k + 1] if k + 1 < len(starts) else n
        ax.text(-0.21, 1 - (s + end) / 2 / n, traits[s].replace("_", " "), transform=ax.transAxes, ha="right",
                va="center", fontsize=7.5, fontweight="bold", color=INK)
    ax.set_xticks([])
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(im, cax=fig.add_subplot(grid[0, 1]))
    cbar.set_label("change since today (share, 0-1)", fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    av = 100 * abundance.values
    amax = np.nanmax(np.abs(av))
    ax_a.imshow(av, cmap=DIVERGING, norm=TwoSlopeNorm(0, -amax, amax), aspect="auto")
    for j, v in enumerate(av[0]):
        ax_a.text(j, 0, f"{v:+.0f}%", ha="center", va="center", fontsize=7, color=INK)
    ax_a.set_yticks([0], ["total abundance"], fontsize=7.5, fontweight="bold")
    ax_a.set_xticks(range(len(columns)), [f"{g}" for _, _, g in columns], fontsize=7)
    for k, (s, p) in enumerate(COLUMNS):
        ax_a.text(len(GCMS) * k + (len(GCMS) - 1) / 2, 2.3, f"{s.upper().replace('SSP', 'SSP')}\n{p}", ha="center", va="top", fontsize=7.5,
                  color=INK, transform=ax_a.transData)
    ax_a.tick_params(length=0)
    for spine in ax_a.spines.values():
        spine.set_visible(False)
    for x in [len(GCMS) * k - 0.5 for k in range(1, len(COLUMNS))]:
        ax.axvline(x, color="w", lw=3)
        ax_a.axvline(x, color="w", lw=3)
    ax.set_title(f"Projected change since today, {description} (numbers = percentage points; dot = confident in > 50% of cells)",
                 fontsize=8.5, color=INK, loc="left", x=-0.40)
    fig.savefig(out / f"projection_heatmap{tag}.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    # ---------- 2. Top changes under SSP5-8.5 at the end of the century ----------
    end = shares[(shares["scenario"] == "ssp585") & (shares["period"] == END)]
    mean = end.groupby(["trait", "output"])["change"].mean()
    top = mean.abs().sort_values(ascending=False).head(args.top).index
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(top) + 1.2))
    for i, key in enumerate(top[::-1]):
        rows = end.set_index(["trait", "output"]).loc[[key]]
        for k, (_, r) in enumerate(rows.sort_values("gcm").iterrows()):
            y = i + (k - (len(GCMS) - 1) / 2) * 0.22
            ax.annotate("", xy=(r["present"] + r["change"], y), xytext=(r["present"], y),
                        arrowprops=dict(arrowstyle="-|>", color=COLORS[r["gcm"]], lw=1.6, mutation_scale=9))
            ax.plot(r["present"], y, "o", ms=4, color=COLORS[r["gcm"]], mec="w", mew=0.8)
            ax.text(max(r["present"], r["present"] + r["change"]) + 0.008, y, f"{100 * r['change']:+.0f} pp, {r['confident']:.0%} conf.",
                    va="center", fontsize=6.5, color=MUTED)
    ax.set_yticks(range(len(top)), [f"{t.replace('_', ' ')}: {short(o, t)}" for t, o in top[::-1]], fontsize=7.5)
    ax.set_xlabel(f"share of the community (mean over the {n_cells:,} cells)", fontsize=8)
    ax.grid(axis="x", color="#e6e5e1", lw=0.6)
    ax.set_axisbelow(True)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(length=0, labelsize=7.5)
    ends = np.concatenate([end.set_index(["trait", "output"]).loc[top, "present"].values,
                           (end.set_index(["trait", "output"]).loc[top, ["present", "change"]].sum(axis=1)).values])
    ax.set_xlim(max(0, ends.min() - 0.03), ends.max() + 0.14)
    handles = [plt.Line2D([], [], color=c, marker="o", lw=1.6, ms=4, label=g) for g, c in COLORS.items() if g in GCMS]
    ax.legend(handles=handles, frameon=False, fontsize=7.5, loc="lower right")
    ax.set_title(f"Largest changes, SSP5-8.5 {END}, {description}\n(dot = today, arrow head = future)", fontsize=9, loc="left", color=INK)
    fig.tight_layout()
    fig.savefig(out / f"projection_top_changes{tag}.png", dpi=140)
    plt.close(fig)
    print(f"Written {out / f'projection_heatmap{tag}.png'} and {out / f'projection_top_changes{tag}.png'}")
