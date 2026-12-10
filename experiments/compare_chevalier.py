r"""Script to compare our present-day map with the maps of Chevalier et al. (2025, Sci. Rep. 15:39076).

Their saved maps (FOLDER_CHEVALIER_MAPS, by Luc Vandenbulcke) are on the hindcast grid and for another trait
set (FunctCompoBIOT: MSed, BT, SedW, FeedMech, bioturbation and bio-irrigation potentials), so only spatial
Spearman correlations over the NW shelf are computed. Every cell of their grid takes the value of the nearest
wet cell of our map (HR grid), within --max_km. Their own NN and GPR maps are correlated too, as a reference
for how much two methods agree. Light enough for the login node:
    python experiments/compare_chevalier.py --map final_maps/HR_ECE_hist_final.nc
"""

import argparse
import numpy as np
import pandas as pd
import xarray as xr

from scipy.stats import spearmanr

# isort: split
from benthic.config import FOLDER_CHEVALIER_MAPS
from benthic.data.climate import nearest
from benthic.model import TRAIT_OUTPUTS

FAMILIES = {  # their modalities, and our trait they correspond to
    "MSed": (["MSed1", "MSed2", "MSed3", "MSed4"], "sediment_mixing_type"),
    "BT": (["BT.1", "BT.2", "BT.3"], "endo_bioconstruction_type"),
    "SedW": (["SedW.Sup", "SedW.2", "SedW.5", "SedW.10"], "endo_bioconstruction_depth"),
    "FeedMech": (["FeedMech.DF", "FeedMech.SFF", "FeedMech.SSFF", "FeedMech.GB"], "feeding_type"),
}


def theirs(name: str, kind: str = "GPR") -> xr.DataArray:
    ds = xr.open_dataset(FOLDER_CHEVALIER_MAPS / f"{name}_{kind}.nc")
    v = ds[name if name in ds else name + "_mean"]  # NN files hold an ensemble and its mean
    return v.where(v > 0) if name.endswith("Pot") else v


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Spatial correlation with the maps of Chevalier et al. (2025).")
    parser.add_argument("--map", required=True, help="Present-day map of run_map.py.")
    parser.add_argument("--max_km", type=float, default=3.0, help="Largest distance to the nearest cell of our map.")
    args = parser.parse_args()

    # Our map on their grid (nearest wet cell of ours)
    m = xr.open_dataset(args.map)
    reference = theirs("BiotubPot")
    lat, lon = reference.lat.values.ravel(), reference.lon.values.ravel()
    ours_cells = np.where(np.isfinite(m["total_abundance"].values.ravel()))[0]
    located = np.isfinite(lat) & np.isfinite(lon)
    index, km = np.zeros(lat.size, dtype=int), np.full(lat.size, np.inf)
    index[located], km[located] = nearest(m.lat.values.ravel()[ours_cells], m.lon.values.ravel()[ours_cells], lat[located], lon[located], return_km=True)
    close = km <= args.max_km
    ours = lambda name: np.where(close, m[name].values.ravel()[ours_cells][index], np.nan)
    flat = lambda da: da.values.ravel()

    def corr(a: np.ndarray, b: np.ndarray) -> float:
        ok = np.isfinite(a) & np.isfinite(b)
        return spearmanr(a[ok], b[ok])[0]

    pd.set_option("display.width", 200)
    print(f"Cells of their grid covered by our map (within {args.max_km:g} km): {close.sum()}")
    rows = {}
    for t in ["BiotubPot", "BioIrrigPot"]:
        a = flat(theirs(t))
        rows[t] = {o: corr(a, ours(o)) for o in ["mi", "ir", "de", "total_abundance"]}
        rows[t]["their NN vs GPR"] = corr(np.where(close, a, np.nan), flat(theirs(t, "NN")))
    print("Community indices (Spearman over the common cells)")
    print(pd.DataFrame(rows).T.round(2).to_string())
    for family, (names, trait) in FAMILIES.items():
        cols = [o + "_share" if o + "_share" in m else o for o in TRAIT_OUTPUTS[trait]]
        table = pd.DataFrame({n: {c.replace(trait + "_", ""): corr(flat(theirs(n)), ours(c)) for c in cols} for n in names})
        means = {n: float(np.nanmean(np.where(close, flat(theirs(n)), np.nan))) for n in names}
        print(f"\n{family} (theirs, columns; mean share over the common cells: {', '.join(f'{k} {v:.2f}' for k, v in means.items())}) vs our {trait} (rows)")
        print(table.round(2).to_string())
