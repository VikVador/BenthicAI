import numpy as np
import xarray as xr
import math
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
from scipy.stats import spearmanr

from benthic.data.const import DATASET_OUTPUT_VARIABLES


def plot_rmse():
    return None


def plot_bias():
    return None


def plot_r2_score():
    return None 


def plot_data_distribution():
    return None


def plot_data_correlation(dir):
    return None


def load_files(path_to_results, metric, standardized=False):
    if not path_to_results.exists():
        raise FileNotFoundError(f"Results folder does not exist: {path_to_results}")

    target_name = f"standardized_{metric}" if standardized else metric
    arrays = []

    # Use precomputed metric files: <fold>_<metric>.npy
    for file in sorted(path_to_results.glob("*.npy")):
        is_target_metric = file.stem.endswith(f"_{target_name}")
        if not standardized:
            is_target_metric = is_target_metric and not file.stem.endswith(
                f"_standardized_{metric}"
            )
        if is_target_metric:
            arrays.append(np.load(file))

    if not arrays:
        Warning(f"No files found for metric '{target_name}' in {path_to_results}")
        return None

    return np.concatenate(arrays, axis=0)


def create_stacked_dataframe(coords, y_true, metrics):
    """Build a row-stacked DataFrame with explicit columns for each array dimension."""
    if coords is None:
        raise ValueError("'coords' is required to build the DataFrame.")

    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError(f"Expected coords shape (N, 3), got {coords.shape}")

    if y_true.ndim != 2:
        raise ValueError(f"Expected y_true to be 2D, got shape {y_true.shape}")

    if y_true.shape[1] != len(DATASET_OUTPUT_VARIABLES):
        raise ValueError(
            f"Expected y_true to have {len(DATASET_OUTPUT_VARIABLES)} columns, got {y_true.shape[1]}"
        )

    data = {
        "lat": coords[:, 0],
        "lon": coords[:, 1],
        "depth": coords[:, 2],
    }

    for i, output_name in enumerate(DATASET_OUTPUT_VARIABLES):
        data[str(output_name)] = y_true[:, i]

    # metrics must be a dict: {"metric_name": ndarray, ...}
    for metric_name, metric_array in metrics.items():
        if metric_array is None:
            continue
        if metric_array.shape[0] != y_true.shape[0]:
            raise ValueError(
                f"Row mismatch for {metric_name}: expected {y_true.shape[0]}, got {metric_array.shape[0]}"
            )

        if metric_array.ndim == 1:
            data[str(metric_name)] = metric_array
        elif metric_array.ndim == 2:
            if metric_array.shape[1] != len(DATASET_OUTPUT_VARIABLES):
                raise ValueError(
                    f"Expected {metric_name} to have {len(DATASET_OUTPUT_VARIABLES)} columns, got {metric_array.shape[1]}"
                )
            for j, output_name in enumerate(DATASET_OUTPUT_VARIABLES):
                data[f"{str(metric_name)}_{str(output_name)}"] = metric_array[:, j]
        else:
            raise ValueError(
                f"Expected {metric_name} to be 1D or 2D, got shape {metric_array.shape}"
            )
    return pd.DataFrame(data)


def average_stacked_dataframe_by_coords(stacked_df):
    """Average all numeric columns for rows that share the same coordinates."""
    coord_cols = ["lat", "lon", "depth"]
    return stacked_df.groupby(coord_cols, as_index=False).mean(numeric_only=True)


def plot_maps(
    df,
    value_columns,
    output_dir,
    bathy_nc_path=None,
    bathy_var_name="bathymetry",
    zoom_in=(26.5, 32.0, 41.95, 47.0),
    bathy_contours=(25, 50, 100, 150),
    cmap="viridis",
):
    """Plot full and zoomed maps for selected columns using lat/lon from a DataFrame."""
    if isinstance(value_columns, str):
        value_columns = [value_columns]

    required_cols = {"lat", "lon"}
    if not required_cols.issubset(df.columns):
        raise ValueError("DataFrame must contain 'lat' and 'lon' columns.")

    missing = [col for col in value_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Columns not found in DataFrame: {missing}")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    bathy_ds = None
    if bathy_nc_path is not None:
        bathy_ds = xr.open_dataset(bathy_nc_path)
        if bathy_var_name not in bathy_ds:
            raise ValueError(f"Variable '{bathy_var_name}' not found in {bathy_nc_path}")
        if "lat" not in bathy_ds or "lon" not in bathy_ds:
            raise ValueError("Bathymetry dataset must contain 'lat' and 'lon' variables.")

    lon = df["lon"].to_numpy()
    lat = df["lat"].to_numpy()

    for column in value_columns:
        values = df[column].to_numpy()
        valid = np.isfinite(lon) & np.isfinite(lat) & np.isfinite(values)

        # Full map
        fig, ax = plt.subplots(figsize=(16, 9))
        sc = ax.scatter(
            lon[valid],
            lat[valid],
            c=values[valid],
            cmap=cmap,
            s=18,
            edgecolors="none",
        )

        if bathy_ds is not None:
            ax.contour(
                bathy_ds["lon"].values,
                bathy_ds["lat"].values,
                bathy_ds[bathy_var_name].values,
                levels=bathy_contours,
                colors="#FFFFFF",
                linewidths=0.8,
            )

        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.set_title(column)
        cb = fig.colorbar(sc, ax=ax)
        cb.set_label(column)
        ax.grid(False)

        fig.savefig(output_dir / f"{column}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

        # Zoomed map (same bounds as make_map scripts)
        zoom_mask = (
            valid
            & (lon >= zoom_in[0])
            & (lon <= zoom_in[1])
            & (lat >= zoom_in[2])
            & (lat <= zoom_in[3])
        )

        fig, ax = plt.subplots(figsize=(10, 10))
        sc = ax.scatter(
            lon[zoom_mask],
            lat[zoom_mask],
            c=values[zoom_mask],
            cmap=cmap,
            s=20,
            edgecolors="none",
        )

        if bathy_ds is not None:
            ax.contour(
                bathy_ds["lon"].values,
                bathy_ds["lat"].values,
                bathy_ds[bathy_var_name].values,
                levels=bathy_contours,
                colors="#FFFFFF",
                linewidths=0.8,
            )

        ax.set_xlim(zoom_in[0], zoom_in[1])
        ax.set_ylim(zoom_in[2], zoom_in[3])
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.set_title(f"zoom_{column}")
        cb = fig.colorbar(sc, ax=ax)
        cb.set_label(column)
        ax.grid(False)

        fig.savefig(output_dir / f"zoom_{column}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

    if bathy_ds is not None:
        bathy_ds.close()



if __name__ == "__main__":

    PATH_DATASET = "/gpfs/projects/acad/bsmfc/benthicAI/models/baselines/random_forest_h11qk58q"
    path_to_dir = Path(PATH_DATASET)
    coords = load_files(path_to_dir, "coords")
    y_pred = load_files(path_to_dir, "y_pred")
    y_true = load_files(path_to_dir, "y_true")
    y_var = load_files(path_to_dir, "y_var")
    rmse = load_files(path_to_dir, "rmse")
    bias = load_files(path_to_dir, "bias")
    #r2_score = load_files(path_to_dir, "r2_score")

    metrics = {
        "y_pred": y_pred,
        "y_var": y_var,
        "rmse": rmse,
        "bias": bias,
        #"r2_score": r2_score,
    }

    stacked_df = create_stacked_dataframe(coords, y_true, metrics)
    print(stacked_df.shape)
    print(stacked_df.head())

    averaged_df = average_stacked_dataframe_by_coords(stacked_df)
    print(averaged_df.shape)
    print(averaged_df.head())
