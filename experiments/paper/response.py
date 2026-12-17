r"""Response of the traits to bottom temperature and oxygen, with the other inputs of real cells.

The ranges of votemper_mean and dox_mean over the training stations are cut into N values each. For POSITIONS cells
drawn at random on the present map (depth <= 200 m), the final GP predicts the traits at every pair of values, the
other inputs kept at those of the cell; the minima (votemper_min, dox_min) move with their mean, by the same shift.
Outputs (in <results>/figures/Response), for the posegrp and the indices but deposit feeding:
    - response_mean: the mean response over the cells,
    - response_sd:   its standard deviation between the cells,
    - response.npz:  the responses of every cell,
with the training stations as dots.

Usage, from the root of the repository:
    python experiments/paper/response.py --results experiments/diagnostics/results
"""

import argparse
import matplotlib.pyplot as plt
import numpy as np
import torch

from pathlib import Path

# isort: split
from benthic.config import PATH_RUN_FEATURES_TRAIN
from benthic.data.climate import read_run_features
from benthic.data.dataset import load_stations
from benthic.data.traits import MODALITY, NAMES
from benthic.models import gp
from benthic.plots import FONT, WIDTH, save, style

N, POSITIONS, SAMPLES = 64, 128, 64
ROWS = [["posegrp1", "posegrp2", "posegrp3"], ["de", "mi", "ir"]]
MOVES = {"votemper_mean": "votemper_min", "dox_mean": "dox_min"}  # a minimum moves with its mean

README = """Response of the traits to bottom temperature and oxygen
=======================================================

Question: how does the Gaussian process (final model, fitted on all {n} stations) respond to bottom temperature
and bottom oxygen alone, and how much does this response depend on the other inputs?

Method
1. Grid. The ranges of mean bottom temperature (votemper_mean, {t0:.1f}-{t1:.1f} degC) and mean bottom oxygen (dox_mean,
   {o0:.1f}-{o1:.1f} mmol m-3) over the {n} training stations are each cut into {N} equally spaced values: {N} x {N} = {NN}
   pairs.
2. Cells. {P} cells are drawn at random (seed 0) among the cells of the present map (ECE_hist 2008-2018,
   depth <= 200 m).
3. Inputs. For every cell and every pair, the inputs are those of the cell, except:
   - votemper_mean and dox_mean, set to the values of the pair,
   - votemper_min and dox_min, shifted by the same amount as their mean (so that a minimum stays below its mean),
   - {kept}, kept at the values of the cell.
4. Prediction. The final GP predicts every trait at the {P} x {NN} = {PNN} inputs (mean of {S} posterior samples
   of the latents per input).
5. Summary, at every pair:
   - response_mean: the mean of the {P} predictions (the response to temperature and oxygen),
   - response_sd:   their standard deviation (how much the other inputs of the cell change the response).

Reading the figures
- One panel per trait: the 3 posegrp shares (episodic, opportunistics, precocial) and 3 bioturbation indices
  (biodeposition, biomixing, bioirrigation); all without unit, between 0 and 1.
- White lines: contour lines, with their values. White dots: the {n} training stations.
- Far from the white dots (warm water, low oxygen), no station was seen in training: the GP extrapolates there
  and tends to its prior mean, so the response should not be read as a learned effect.

Files
- response_mean.pdf/.png, response_sd.pdf/.png: the figures.
- response.npz: t, o (the grid), cells (the inputs of the {P} cells), and the raw predictions of every trait,
  ({P} cells, {N} oxygen, {N} temperature).

Code: experiments/paper/response.py, from the root of the repository:
    python experiments/paper/response.py --results experiments/diagnostics/results
"""


def responses(fitted: dict) -> tuple:
    r"""Temperatures (N,), oxygens (N,), {variable: (POSITIONS, N oxygen, N temperature)} of the final GP, and the
    temperature and oxygen of the stations (n, 2), and the inputs of the cells (POSITIONS, d)."""
    features = fitted["features"]
    T, O = features.index("votemper_mean"), features.index("dox_mean")
    stations = load_stations(features)["X"]
    t = np.linspace(stations[:, T].min(), stations[:, T].max(), N)
    o = np.linspace(stations[:, O].min(), stations[:, O].max(), N)
    tt, oo = np.meshgrid(t, o)
    cells, _, _ = read_run_features(str(PATH_RUN_FEATURES_TRAIN), features, 200)
    cells = cells[np.random.default_rng(0).choice(len(cells), POSITIONS, replace=False)]

    out = {v: np.empty((POSITIONS, N, N)) for row in ROWS for v in row}
    for p, cell in enumerate(cells):
        X = np.repeat(cell[None], N * N, axis=0)
        for column, values in ((T, tt.ravel()), (O, oo.ravel())):
            X[:, features.index(MOVES[features[column]])] += values - cell[column]
            X[:, column] = values
        predicted = gp.predict(fitted, X, samples=SAMPLES, seed=p)
        for v in out:
            trait, k = MODALITY[v]
            out[v][p] = predicted[trait][0][:, k].reshape(N, N)
        print(f"position {p + 1}/{POSITIONS}", flush=True)
    return t, o, out, stations[:, [T, O]], cells


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Response of the traits to bottom temperature and oxygen."
    )
    parser.add_argument("--results", type=str, default="experiments/diagnostics/results")
    args = parser.parse_args()
    results = Path(args.results)
    out = results / "figures" / "Response"
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)

    fitted = torch.load(results / "final_gp.pt", weights_only=False)
    t, o, response, stations, cells = responses(fitted)
    np.savez(out / "response.npz", t=t, o=o, cells=cells, **response)
    moved = {*MOVES, *MOVES.values()}
    kept = [f for f in fitted["features"] if f not in moved]
    (out / "README.txt").write_text(
        README.format(
            n=len(stations), t0=t[0], t1=t[-1], o0=o[0], o1=o[-1], N=N, NN=N * N, P=POSITIONS,
            PNN=POSITIONS * N * N, S=SAMPLES, kept=", ".join(kept[:-1]) + " and " + kept[-1],
        )
    )  # fmt: skip

    style(constrained=False)
    for kind, cmap in (("mean", "viridis"), ("sd", "magma")):
        fig, axes = plt.subplots(
            2,
            3,
            figsize=(WIDTH, 4.0),
            sharex=True,
            sharey=True,
            gridspec_kw=dict(wspace=0.38, hspace=0.32),
        )
        for r, row in enumerate(ROWS):
            for c, v in enumerate(row):
                ax = axes[r, c]
                field = response[v].mean(0) if kind == "mean" else response[v].std(0)
                image = ax.pcolormesh(t, o, field, cmap=cmap, shading="nearest", rasterized=True)
                lines = ax.contour(t, o, field, levels=5, colors="white", linewidths=0.4)
                ax.clabel(lines, fontsize=FONT - 3, fmt="%.2f")
                ax.scatter(
                    stations[:, 0],
                    stations[:, 1],
                    s=1.2,
                    c="white",
                    edgecolors="black",
                    linewidths=0.15,
                )
                title = ax.set_title(r"$\mathbf{" + NAMES[v] + r"}$ [$-$]", fontsize=FONT, pad=6)
                title.set_math_fontfamily("dejavusans")
                bar = fig.colorbar(image, ax=ax, pad=0.03, fraction=0.07, aspect=16)
                bar.ax.tick_params(labelsize=FONT - 2, length=2)
                bar.ax.yaxis.set_major_locator(plt.MaxNLocator(4))
                ax.tick_params(labelsize=FONT - 1, length=2)
        fig.supxlabel(r"Temperature [$^\circ$C]", fontsize=FONT, y=0.005)
        fig.supylabel(r"Oxygen [$\mathrm{mmol\,m^{-3}}$]", fontsize=FONT, x=0.055)
        save(fig, out / f"response_{kind}")
    print(f"Figures in {out}")
