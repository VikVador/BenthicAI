r"""A collection of tools to train a Gaussian Process."""

import numpy as np
import wandb

from benthic.data.tools import Statistics
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    RBF,
    ConstantKernel,
    Matern,
    RationalQuadratic,
    WhiteKernel,
)


def kernel_from_config(config_gp: dict, d: int) -> object:
    r"""Build a kernel from explicit GP hyperparameters.

    Expected keys (with defaults):
      - kernel_family: "RBF" | "Matern" | "RationalQuadratic"
      - scale: 1.0
      - scale_bounds: (1e-3, 1e3)
      - length_scale: 1.0
      - length_scale_bounds: (1e-2, 10.0)
      - noise_level: 1e-2
      - noise_level_bounds: (1e-6, 1.0)
      - nu (for Matern): 1.5
      - rq_alpha (for RationalQuadratic): 1.0
    """

    def _as_float_bounds(value, default):
        if value is None:
            return tuple(float(x) for x in default)
        return tuple(float(x) for x in value)

    family = str(config_gp.get("kernel_family", "RBF"))
    scale = float(config_gp.get("scale", 1.0))
    scale_bounds = _as_float_bounds(config_gp.get("scale_bounds"), (1e-3, 1e3))
    length_scale = float(config_gp.get("length_scale", 1.0))
    length_scale_bounds = _as_float_bounds(config_gp.get("length_scale_bounds"), (1e-2, 10.0))
    noise_level = float(config_gp.get("noise_level", 1e-2))
    noise_level_bounds = _as_float_bounds(config_gp.get("noise_level_bounds"), (1e-6, 1.0))

    ls_vector = [length_scale] * int(d)

    if family == "RBF":
        base = RBF(length_scale=ls_vector, length_scale_bounds=length_scale_bounds)
    elif family == "Matern":
        nu = float(config_gp.get("nu", 1.5))
        base = Matern(length_scale=ls_vector, nu=nu, length_scale_bounds=length_scale_bounds)
    elif family == "RationalQuadratic":
        rq_alpha = float(config_gp.get("rq_alpha", 1.0))
        base = RationalQuadratic(
            length_scale=length_scale,
            alpha=rq_alpha,
            length_scale_bounds=length_scale_bounds,
        )
    else:
        raise ValueError(f"Unknown kernel family: {family}")

    return (
        ConstantKernel(scale, scale_bounds) * base
        + WhiteKernel(noise_level=noise_level, noise_level_bounds=noise_level_bounds)
    )


def training_gp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    model_folder: str,
    fold_idx: int,
    config: dict,
):
    """Train a Gaussian Process.

    Arguments:
        X_train: Input data for training.
        y_train: Output data for training.
        X_val: Input data for validation.
        y_val: Output data for validation.
        model_folder: Path to the folder where the model will be saved.
        fold_idx: Index of the fold for k-fold cross-validation (inner loop).
        config: Training configuration dictionary.
    """

    # Standardizing data (using training set statistics to leak no information from validation set)
    stats_X, stats_y = Statistics(), Statistics()
    stats_X.fit(X_train), stats_y.fit(y_train)
    X_train, y_train, X_val, y_val = (
        stats_X.standardize(X_train),
        stats_y.standardize(y_train),
        stats_X.standardize(X_val),
        stats_y.standardize(y_val),
    )

    # Initializing the Gaussian Process Regressor
    fold_kernel = kernel_from_config(config["config_gp"], d=X_train.shape[1])

    fold_gpr = GaussianProcessRegressor(
        kernel=fold_kernel,
        n_restarts_optimizer=int(config["config_gp"].get("n_restarts_optimizer", 0)),
    )

    # Training
    fold_gpr.fit(X_train, y_train)

    # Predictions on train and validation
    y_mean_val, y_std_val = fold_gpr.predict(X_val, return_std=True)

    rmse_loss = np.sqrt(np.mean((y_mean_val - y_val) ** 2))

    # Logging the final validation loss for the fold
    wandb.log({"Training & Validation / Final Validation Loss (GP)": rmse_loss})

    # Saving results and validation set (standardized)
    np.save(model_folder / f"{fold_idx}_standardized_y_true.npy",      y_val)
    np.save(model_folder / f"{fold_idx}_standardized_y_pred_mean.npy", y_mean_val)
    np.save(model_folder / f"{fold_idx}_standardized_y_pred_var.npy",  y_std_val ** 2)

    # Unscaling the data
    y_val, y_mean_val, y_std_val = (
        stats_y.unstandardize(y_val),
        stats_y.unstandardize(y_mean_val),
        stats_y.unstandardize(y_std_val),
    )

    # Saving results and validation set
    np.save(model_folder / f"{fold_idx}_y_true.npy",      y_val)
    np.save(model_folder / f"{fold_idx}_y_pred_mean.npy", y_mean_val)
    np.save(model_folder / f"{fold_idx}_y_pred_var.npy",  y_std_val ** 2)
