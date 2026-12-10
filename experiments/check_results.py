import argparse

import numpy as np

from benthic.config import FOLDER_MODEL_GP, FOLDER_MODEL_NN
from benthic.diagnostics import error_metrics


def collect_metrics(path_to_results, metric):
    arrays = []
    for file in sorted(path_to_results.glob(f"{metric}_*.npy")):
        arrays.append(np.load(file))
    return arrays


def visualize_results(path_to_results):
    bias_list = collect_metrics(path_to_results, metric='bias')
    r2_list = collect_metrics(path_to_results, metric='r2')
    rmse_list = collect_metrics(path_to_results, metric='rmse')
    
    # Average bias per output per fold: list of (n_outputs,) → stacked to (n_folds, n_outputs)
    bias_per_fold = [np.mean(b, axis=0) for b in bias_list]

    error_metrics.plot_distribution(bias_list)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check training results.")
    parser.add_argument("model_type", choices=["nn", "gp"], help="Type of model (nn or gp).")
    parser.add_argument("model_name", type=str, help="Name of the model folder.")
    args = parser.parse_args()

    path_to_results = FOLDER_MODEL_NN / args.model_name if args.model_type == "nn" else FOLDER_MODEL_GP / args.model_name
    visualize_results(path_to_results)
