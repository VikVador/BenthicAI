r"""Global paths."""

from pathlib import Path

# fmt: off
#
LOCAL           = Path("/gpfs/projects/acad/bsmfc/benthicAI/")
FOLDER_DATASETS = LOCAL / "datasets"

# --- Stations ---
#
# Outputs (traits) of the stations, and their coordinates (STATIONS, 3) with lat, lon, depth
PATH_DATASET_TRAIN_VAL   = FOLDER_DATASETS / "ai" / "training_validation.zarr"
PATH_DATASET_COORDINATES = FOLDER_DATASETS / "ai" / "station_coordinates.pt"

# --- HR climate run (EC-Earth, NW shelf) ---
#
# The only climate data of the model: ECE_hist (2008-2018) for training, ECE_ssp126 and ECE_ssp585
# (2040-2050, 2090-2100) for the projections. The source is on /CECI, which is not mounted on the compute
# nodes, so the files used (data_daily, data_monthly, decadal_stats/stats_month) are read from an exact
# copy on /gpfs, made with rsync from a login node
SOURCE_HR_RUNS = Path("/CECI/proj/uliege/mastdata/Macrobenthos_BS/climate_projections_HR_daily_NWS/v1")
FOLDER_HR_RUNS = FOLDER_DATASETS / "projections" / "climate_projections_HR_daily_NWS" / "v1"
HR_PERIODS = {"ECE_hist": ["2008-2018"], "ECE_ssp126": ["2040-2050", "2090-2100"], "ECE_ssp585": ["2040-2050", "2090-2100"]}

# Decadal input features (value and year-to-year sigma per cell) built by experiments/inputs/build_run_features.py
FOLDER_RUN_FEATURES     = Path("/gpfs/scratch/acad/bsmfc/fadobbat/run_features")
PATH_RUN_FEATURES_TRAIN = FOLDER_RUN_FEATURES / "ECE_hist_2008-2018.nc"
