r"""Script to compare our present-day map (FOLDER_MAPS/present.nc) with the maps of Chevalier et al. (2025).

Their saved maps (Luc Vandenbulcke, results/ below) are on our grid but for another trait set
(FunctCompoBIOT: MSed, BT, SedW, FeedMech, bioturbation and bio-irrigation potentials), so only
spatial Spearman correlations over the NW shelf are computed. Run from the root of the repository.
"""

import xarray as xr, numpy as np, pandas as pd, sys
from scipy.stats import spearmanr
sys.path.insert(0, "experiments")
from run_gp_classifier import TRAIT_OUTPUTS
R = "/gpfs/home/acad/ulg-mast/lvandenb/traits/results/"
from benthic.config import FOLDER_MAPS
m = xr.open_dataset(FOLDER_MAPS / "present.nc")
lat, lon = m.lat.values, m.lon.values
nws = np.isfinite(m.total_abundance.values) & (lon <= 33.6) & (lat >= 42)
def theirs(name, kind="GPR"):
    ds = xr.open_dataset(f"{R}{name}_{kind}.nc")
    v = ds[name if name in ds else name + "_mean"].values  # NN files hold an ensemble and its mean
    return np.where(v > 0, v, np.nan) if name.endswith("Pot") else v
def corr(a, b):
    ok = nws & np.isfinite(a) & np.isfinite(b)
    return spearmanr(a[ok], b[ok])[0]
pd.set_option("display.width", 200)
print("community indices (Spearman over NW shelf cells, n =", nws.sum(), ")")
rows = {}
for t in ["BiotubPot", "BioIrrigPot"]:
    a = theirs(t)
    rows[t] = {o: corr(a, m[o].values) for o in ["mi", "ir", "de", "total_abundance"]}
    rows[t]["their NN vs GPR"] = corr(a, theirs(t, "NN"))
print(pd.DataFrame(rows).T.round(2).to_string())
families = {"MSed": (["MSed1", "MSed2", "MSed3", "MSed4"], "sediment_mixing_type"),
            "BT": (["BT.1", "BT.2", "BT.3"], "endo_bioconstruction_type"),
            "SedW": (["SedW.Sup", "SedW.2", "SedW.5", "SedW.10"], "endo_bioconstruction_depth"),
            "FeedMech": (["FeedMech.DF", "FeedMech.SFF", "FeedMech.SSFF", "FeedMech.GB"], "feeding_type")}
for fam, (names, trait) in families.items():
    ours = [o for o in TRAIT_OUTPUTS[trait]]
    cols = [o + "_share" if o + "_share" in m else o for o in ours]
    t = pd.DataFrame({n: {c.replace(trait + "_", ""): corr(theirs(n), m[c].values) for c in cols} for n in names})
    means = {n: float(np.nanmean(theirs(n)[nws])) for n in names}
    print(f"\n{fam} (theirs, columns; mean share on NW shelf: {', '.join(f'{k} {v:.2f}' for k, v in means.items())}) vs our {trait} (rows)")
    print(t.round(2).to_string())
