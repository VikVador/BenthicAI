r"""Script to redraw the quick-look PNGs of existing maps (run_map_hr.py), with the sampled stations marked.

For every map and variable, writes <map>_<variable>.png next to the map (overwriting the quick-look of the map
job), as the map jobs now do. Run from the root of the repository, e.g.
    python experiments/plot_quicklooks.py final_maps/*.nc
    python experiments/plot_quicklooks.py final_maps/HR_ECE_hist_final.nc --plot total_abundance mess
"""

import argparse
import matplotlib
import torch
import xarray as xr

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path

# isort: split
from benthic.config import PATH_DATASET_COORDINATES
from benthic.diagnostics.plot_debug import plot_maps, plot_stations

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Quick-look PNGs of maps, with the stations.")
    parser.add_argument("maps", nargs="+", help="NetCDF maps of run_map_hr.py.")
    parser.add_argument("--plot", nargs="*", default=["total_abundance", "nn_distance_ratio"], help="Variables to plot.")
    args = parser.parse_args()

    coords = torch.load(PATH_DATASET_COORDINATES, weights_only=True).numpy()
    for path in args.maps:
        m = xr.open_dataset(path)
        for name in args.plot:
            if name not in m:
                continue
            fig = plot_maps(m.lat.values, m.lon.values, m[name].values, name)
            plot_stations(fig.axes[0], coords)
            out = f"{Path(path).with_suffix('')}_{name}.png"
            fig.savefig(out, dpi=150, bbox_inches="tight")
            plt.close(fig)
            print(f"Written {out}")
