r"""Global paths and configuration helpers."""

from pathlib import Path

# fmt: off
#
LOCAL           = Path("/gpfs/projects/acad/bsmfc/benthicAI/")
FOLDER_DATASETS = LOCAL / "datasets"
FOLDER_MODELS   = LOCAL / "models"

FOLDER_DATASET_AI         = FOLDER_DATASETS / "ai"
FOLDER_DATASET_MODEL      = FOLDER_DATASETS / "model"
FOLDER_DATASET_RAW        = FOLDER_DATASETS / "raw"
FOLDER_DATASET_STATISTICS = FOLDER_DATASETS / "statistics"

# --- Datasets ---
#
# Path to datasets for training, validation and testing
PATH_DATASET_TRAIN_VAL   = FOLDER_DATASET_AI / "training_validation.zarr"
PATH_DATASET_TEST        = FOLDER_DATASET_AI / "test.zarr"
PATH_DATASET_COORDINATES = FOLDER_DATASET_AI / "station_coordinates.pt" # (STATIONS, 3) with lat, lon, depth

# Path to information abour numerical domain
PATH_MODEL_BATHYMETRY = FOLDER_DATASET_MODEL / "bathymetry.nc"
PATH_MODEL_MESH_MASK  = FOLDER_DATASET_MODEL / "mesh_mask.nc"

# Path to benthic traits
PATH_DATA = {
    "seabed"        : FOLDER_DATASET_RAW / "blacksea_seabed_annotated.nc",
    "effect_mod"    : FOLDER_DATASET_RAW / "effect_mod.txt",
    "response_mod"  : FOLDER_DATASET_RAW / "resp_mod.txt",
    "ind_ecol"      : FOLDER_DATASET_RAW / "ind_ecol.txt",
    "environmental" : FOLDER_DATASET_RAW / "environement.txt",
    "pose_grp"      : FOLDER_DATASET_RAW / "pose_grp.csv",
    "labels"        : FOLDER_DATASET_RAW / "labels.csv",
}

# --- Maps ---
#
# NetCDF maps (and their figures) of run_map.py, kept on scratch rather than in the home folder
FOLDER_MAPS = Path("/gpfs/scratch/acad/bsmfc/fadobbat/maps")

# --- HR climate run (EC-Earth, NW shelf) ---
#
# The only climate data of the HR experiments: ECE_hist (2008-2018) for training, ECE_ssp126 and
# ECE_ssp585 (2040-2050, 2090-2100) for the projections. The source is on /CECI, which is not mounted on
# the compute nodes, so the files used (data_daily, data_monthly, decadal_stats/stats_month) are read
# from an exact copy on /gpfs (cluster/jobs/copy_hr_runs.sh)
SOURCE_HR_RUNS = Path("/CECI/proj/mastdata/Macrobenthos_BS/climate_projections_HR_daily_NWS/v1")
FOLDER_HR_RUNS = Path("/gpfs/projects/acad/bsmfc/benthicAI/datasets/projections/climate_projections_HR_daily_NWS/v1")
HR_PERIODS = {"ECE_hist": ["2008-2018"], "ECE_ssp126": ["2040-2050", "2090-2100"], "ECE_ssp585": ["2040-2050", "2090-2100"]}
# Decadal input features (value and year-to-year sigma per cell) built by experiments/build_run_features.py
FOLDER_RUN_FEATURES = Path("/gpfs/scratch/acad/bsmfc/fadobbat/run_features")
PATH_RUN_FEATURES_TRAIN = FOLDER_RUN_FEATURES / "ECE_hist_2008-2018.nc"

# --- Models ---
#
# Path to models trained on the benthic data
FOLDER_MODEL_GP = FOLDER_MODELS / "gp"
FOLDER_MODEL_NN = FOLDER_MODELS / "nn"
