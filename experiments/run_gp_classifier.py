r"""Script to evaluate one GP classifier per trait (variational GP, softmax likelihood, no WandB).

Every trait is a vector of proportions (a soft classification) and gets its own model:
    - proportion groups:  K modalities summing to 1,
    - effect groups:      K modalities divided by the station total, plus log(total) on its own,
    - independent indices (de, mi, ir, dep): two classes [v, 1 - v].

A composition is modelled with K latent GPs f_1..f_K and the probabilities q = softmax(f). The
likelihood is a multinomial with N trials and fractional counts N * p:

    log p(p | f) = N * sum_k p_k log q_k + const

so a modality at 0% simply adds nothing (no zero replacement). N (the dispersion) is estimated
per trait from the stations with identical inputs, as Var_within(p_k) = q_k (1 - q_k) / N.
log(total) has one latent GP and a Gaussian likelihood.

Two options reduce the flexibility that lets the model learn the training stations by heart:
    - --share_kernel trait: the modalities of a trait share their lengthscales (one per input)
      instead of each having its own, so 11 lengthscales per trait instead of 11 * K,
    - --nugget: a learned per-station offset on the latents, q = softmax(f(x) + eps), eps ~ N(0, tau^2),
      tau learned per trait (logistic-normal multinomial). The scatter between stations that the
      environment does not explain goes into tau instead of bending the smooth function f,
    - --priors: log-normal priors on the lengthscales (median --lengthscale_prior, sqrt(#inputs) by
      default, on standardized inputs) and on the amplitudes (median --outputscale_prior), with
      log-standard deviation --prior_width. The hyperparameters are then MAP estimates instead of
      maximum likelihood: short lengthscales and large amplitudes (wiggly functions) need more
      evidence from the data. Hyperparameters start at the prior medians. With
      --outputscale_prior_type exponential, the amplitude prior is exponential with mean
      --outputscale_prior instead: largest at 0, so a trait without signal can become flat.

--features selects the inputs (default DATASET_INPUT_FEATURES), e.g. to swap salinity for bathymetry.
log(total) has a Gaussian likelihood, or with --abundance_likelihood studentt a Student-t one
(learned degrees of freedom), so that a few stations with very low abundance do not pull the
whole function.

Inference is variational, with all distinct training inputs as inducing points (no sparse
approximation). Predictions are samples: q from the latent GPs, then observed proportions
~ Multinomial(N, q) / N, so intervals include the noise of the data. Metrics are the same as
in run_multitask_gp.py (R^2 per output and per trait, 90% coverage, CRPS), with the sklearn GP
as reference.

Two checks that the models learn a relationship rather than the training stations by heart:
    - R^2 on the training stations next to the validation one (a large gap means memorization),
    - --shuffle: outputs shuffled across stations, so R^2 should drop to about 0.
The uncertainty is reported as the mean width of the 90% interval, divided by the spread of the data.

With --wandb_mode online, every fold is a WandB run (grouped by --output) with, for every trait,
the learning curves (loss, R^2 on training and validation every --log_every steps) and the final
lengthscales, and a last run holds the summary tables.

The test folds are never used, except with --final: the models are then trained once on all the
stations outside test fold 0 and evaluated on test fold 0 (the "validation" columns of the
tables and CSVs are then test fold 0). Run it once, with the frozen configuration.

--train_run <features>.nc (build_run_features.py, PATH_RUN_FEATURES_TRAIN for ECE_hist) trains (and
evaluates) on the decadal features of the HR run: the inputs of a station are those of its nearest wet
cell of the run, and nothing else (only the outputs come from the dataset). Stations of the same cell stay
in the same fold. The same model then maps the futures of the run (run_map_hr.py).

--input_sigma (with --train_run) gives the classifier the year-to-year uncertainty of every input: a
station is a Gaussian N(x, diag(sigma^2)) instead of a point, and the RBF kernel is averaged over the two
Gaussians (expected kernel, closed form):
    k(i, j) = prod_d l_d / sqrt(l_d^2 + s_id^2 + s_jd^2) * exp(-1/2 sum_d (x_id - x_jd)^2 / (l_d^2 + s_id^2 + s_jd^2))
so a noisy input both lowers the covariance between stations and blurs the distances along it. The
variance of a station with itself stays the amplitude (k(i, i) = 1). The inducing points are the distinct
training inputs without noise. The sklearn GP does not use sigma (reference).

--index_model chooses the model of the independent indices (de, mi, ir, dep, already scaled to [0, 1]):
    - classifier (default): two classes [v, 1 - v], like a trait (softmax, multinomial with N trials),
    - gaussian: one GP on logit(v) with a Gaussian likelihood (noise learned), like log(total),
    - beta: one GP with a Beta likelihood, mean sigmoid(f) and precision phi learned.
For gaussian and beta, v is first squeezed into (0, 1) as (v (n - 1) + 1/2) / n (n training stations,
Smithson & Verkuilen 2006), and predictions are mapped back and clipped to [0, 1]. The classifier assumes
binomial noise v (1 - v) / N, which shrinks near 0 and 1; the two others learn the noise.

<output>_predictions.csv holds the out-of-fold prediction of every validation station (one row per
model, fold, station and output, with lat, lon, depth, observed, predicted mean and 90% interval), plus
total_abundance and the effect shares. experiments/plot_station_comparison.py maps the errors.
"""

import argparse
import gpytorch
import numpy as np
import os
import pandas as pd
import time
import torch
import wandb
import xarray as xr

from pathlib import Path

# isort: split
from benthic.config import PATH_DATASET_COORDINATES, PATH_DATASET_TRAIN_VAL
from benthic.data.const import (
    DATASET_INPUT_FEATURES,
    DATASET_INPUT_VARIABLES,
    DATASET_OUTPUT_VARIABLES,
    OUTPUT_EFFECT_GROUPS,
    OUTPUT_INDEPENDENT_VARIABLES,
    OUTPUT_PROPORTION_GROUPS,
)
from benthic.config import PATH_RUN_FEATURES_TRAIN
from benthic.data.climate import run_station_features
from benthic.data.dataset import get_datasets, input_groups
from benthic.data.tools import (
    Statistics,
    check_output_groups,
    from_zarr_to_numpy,
    input_feature_names,
    select_features,
)
from run_multitask_gp import INDEX, block_r2, evaluate, fit_predict_sklearn, pooled_metrics

MODELS = ("sklearn", "classifier")

# Output columns of every trait, to summarize per-output metrics by trait
TRAIT_OUTPUTS = {**OUTPUT_PROPORTION_GROUPS, **OUTPUT_EFFECT_GROUPS, **{v: [v] for v in OUTPUT_INDEPENDENT_VARIABLES}}
OUTPUT_TRAIT = {output: trait for trait, outputs in TRAIT_OUTPUTS.items() for output in outputs}


# ===================
#       TARGETS
# ===================
def compositions(y: np.ndarray) -> tuple[dict, np.ndarray]:
    r"""Split the outputs into one composition (n, K) per trait, and log(total) (n,)."""
    total = check_output_groups(y)
    comps = {}
    for name, modalities in {**OUTPUT_PROPORTION_GROUPS, **OUTPUT_EFFECT_GROUPS}.items():
        p = np.clip(y[:, [INDEX[m] for m in modalities]], 0, None)
        comps[name] = p / p.sum(axis=1, keepdims=True)
    for name in OUTPUT_INDEPENDENT_VARIABLES:
        v = np.clip(y[:, INDEX[name]], 0, 1)
        comps[name] = np.stack([v, 1 - v], axis=1)
    return comps, np.log(total)


def assemble(comps: dict, log_total: np.ndarray) -> np.ndarray:
    r"""Inverse of compositions, for any leading dimensions: (..., n_outputs) ordered as DATASET_OUTPUT_VARIABLES."""
    y = np.empty(log_total.shape + (len(DATASET_OUTPUT_VARIABLES),))
    total = np.exp(log_total)
    for name, modalities in OUTPUT_PROPORTION_GROUPS.items():
        y[..., [INDEX[m] for m in modalities]] = comps[name]
    for name, modalities in OUTPUT_EFFECT_GROUPS.items():
        y[..., [INDEX[m] for m in modalities]] = comps[name] * total[..., None]
    for name in OUTPUT_INDEPENDENT_VARIABLES:
        y[..., INDEX[name]] = comps[name][..., 0]
    return y


def dispersion(p: np.ndarray, groups: np.ndarray, max_trials: float) -> float:
    r"""Number of trials N of a multinomial matching the spread within groups of identical inputs.

    For a multinomial, sum_k Var(p_k) = sum_k q_k (1 - q_k) / N, with q the group mean. Falls back
    to max_trials when there is no spread (or no replicated group).
    """
    members = [m for m in (np.where(groups == g)[0] for g in np.unique(groups)) if len(m) > 1]
    if not members:
        return max_trials
    var_within = sum(((p[m] - p[m].mean(axis=0)) ** 2).sum() for m in members) / sum(len(m) - 1 for m in members)
    q = np.concatenate([np.repeat(p[m].mean(axis=0, keepdims=True), len(m), axis=0) for m in members])
    expected = (q * (1 - q)).sum(axis=1).mean()
    return float(np.clip(expected / var_within, 1, max_trials)) if var_within > 0 else max_trials


# ===================
#        MODEL
# ===================
class UncertainInputRBFKernel(gpytorch.kernels.Kernel):
    r"""RBF kernel averaged over Gaussian noise of the inputs (see the module docstring).

    The inputs are [x, sigma]: the first half of the columns are the values, the second half their
    standard deviations, on the same (standardized) scale; ard_num_dims is the number of values.
    """

    has_lengthscale = True

    def __init__(self, ard_num_dims: int, **kwargs):
        super().__init__(ard_num_dims=ard_num_dims, **kwargs)
        # One lengthscale per value, but the inputs have twice as many columns (values and sigmas)
        self.ard_num_dims = 2 * ard_num_dims

    def forward(self, x1, x2, diag=False, **params):
        d = x1.shape[-1] // 2
        if diag:
            shape = torch.broadcast_shapes(self.batch_shape, x1.shape[:-2]) + x1.shape[-2:-1]
            return torch.ones(shape, dtype=x1.dtype, device=x1.device)
        l2 = self.lengthscale.pow(2)  # (*batch, 1, d)
        exponent, log_prefactor = 0, 0
        for j in range(d):  # one input at a time: (n1, n2) tensors instead of (n1, n2, d)
            v = l2[..., j].unsqueeze(-1) + x1[..., d + j].pow(2).unsqueeze(-1) + x2[..., d + j].pow(2).unsqueeze(-2)
            exponent = exponent + (x1[..., j].unsqueeze(-1) - x2[..., j].unsqueeze(-2)).pow(2) / v
            log_prefactor = log_prefactor + 0.5 * torch.log(l2[..., j].unsqueeze(-1) / v)
        covariance = torch.exp(log_prefactor - 0.5 * exponent)
        if x1.shape == x2.shape and torch.equal(x1, x2):
            # Same stations: a station is perfectly correlated with itself, whatever its noise
            eye = torch.eye(x1.shape[-2], dtype=x1.dtype, device=x1.device)
            covariance = covariance * (1 - eye) + eye
        return covariance


class LatentGP(gpytorch.models.ApproximateGP):
    r"""num_latents independent GPs, variational with inducing points fixed at the inputs.

    Every latent has its own amplitude and constant mean. With share_kernel, they share one set of
    ARD lengthscales; otherwise each latent has its own.

    Arguments:
        priors: Optional (lengthscale median, outputscale median, log-standard deviation, outputscale
                prior type) of the priors on the hyperparameters, which also start at the medians.
                The lengthscale prior is log-normal; the outputscale one log-normal or exponential
                (then with mean the given median).
    """

    def __init__(self, inducing_points: torch.Tensor, num_latents: int, kernel: str, share_kernel: bool = False, priors: tuple | None = None,
                 input_sigma: bool = False):
        batch = torch.Size([num_latents])
        distribution = gpytorch.variational.CholeskyVariationalDistribution(len(inducing_points), batch_shape=batch)
        strategy = gpytorch.variational.IndependentMultitaskVariationalStrategy(
            gpytorch.variational.VariationalStrategy(
                self,
                inducing_points.expand(num_latents, *inducing_points.shape).clone(),
                distribution,
                learn_inducing_locations=False,
            ),
            num_tasks=num_latents,
        )
        super().__init__(strategy)

        num_inputs = inducing_points.shape[1] // 2 if input_sigma else inducing_points.shape[1]
        base_batch = torch.Size([]) if share_kernel else batch
        lengthscale_prior = outputscale_prior = None
        if priors is not None:
            lengthscale, outputscale, width, outputscale_type = priors
            lengthscale_prior = gpytorch.priors.LogNormalPrior(float(np.log(lengthscale)), width)
            if outputscale_type == "exponential":
                outputscale_prior = gpytorch.priors.GammaPrior(1.0, 1.0 / outputscale)
            else:
                outputscale_prior = gpytorch.priors.LogNormalPrior(float(np.log(outputscale)), width)
        if input_sigma:
            if kernel != "rbf":
                raise ValueError("--input_sigma needs --kernel rbf")
            base = UncertainInputRBFKernel(ard_num_dims=num_inputs, batch_shape=base_batch, lengthscale_prior=lengthscale_prior)
        elif kernel == "rbf":
            base = gpytorch.kernels.RBFKernel(ard_num_dims=num_inputs, batch_shape=base_batch, lengthscale_prior=lengthscale_prior)
        else:
            base = gpytorch.kernels.MaternKernel(nu=2.5, ard_num_dims=num_inputs, batch_shape=base_batch, lengthscale_prior=lengthscale_prior)
        self.mean_module = gpytorch.means.ConstantMean(batch_shape=batch)
        self.covar_module = gpytorch.kernels.ScaleKernel(base, batch_shape=batch, outputscale_prior=outputscale_prior)
        if priors is not None:
            self.covar_module.base_kernel.lengthscale = lengthscale
            self.covar_module.outputscale = outputscale

    def forward(self, x):
        return gpytorch.distributions.MultivariateNormal(self.mean_module(x), self.covar_module(x))


class SoftLabelLikelihood(gpytorch.likelihoods.Likelihood):
    r"""Multinomial with num_trials trials and fractional counts: N * sum_k p_k log softmax(f + eps)_k.

    With a nugget, eps ~ N(0, tau^2) is an offset per station and latent, with tau learned. The
    expectation over q(f) and eps is a Monte Carlo average over num_samples draws.
    """

    def __init__(self, num_trials: float, num_samples: int, nugget: bool = False, nugget_init: float = 0.5):
        super().__init__()
        self.num_trials, self.num_samples, self.has_nugget = num_trials, num_samples, nugget
        if nugget:
            # softplus(raw) = nugget_init
            self.raw_nugget = torch.nn.Parameter(torch.tensor(float(np.log(np.expm1(nugget_init)))))

    @property
    def nugget(self) -> torch.Tensor:
        return torch.nn.functional.softplus(self.raw_nugget) if self.has_nugget else torch.tensor(0.0)

    def add_nugget(self, f: torch.Tensor) -> torch.Tensor:
        return f + self.nugget * torch.randn_like(f) if self.has_nugget else f

    def forward(self, function_samples, *args, **kwargs):
        return torch.distributions.Categorical(logits=self.add_nugget(function_samples))

    def expected_log_prob(self, observations, function_dist, *args, **kwargs):
        f = self.add_nugget(function_dist.rsample(torch.Size([self.num_samples])))
        return self.num_trials * (observations * torch.log_softmax(f, dim=-1)).sum(dim=-1).mean(dim=0)


class StudentTNoiseLikelihood(gpytorch.likelihoods.Likelihood):
    r"""Student-t noise y = f + scale * t_df, with scale and df > 2 learned.

    The expectation over q(f) is a Monte Carlo average over num_samples draws.
    """

    def __init__(self, num_samples: int, scale_init: float = 0.5, df_init: float = 4.0):
        super().__init__()
        self.num_samples = num_samples
        # softplus(raw) = scale_init, 2 + softplus(raw) = df_init
        self.raw_scale = torch.nn.Parameter(torch.tensor(float(np.log(np.expm1(scale_init)))))
        self.raw_df = torch.nn.Parameter(torch.tensor(float(np.log(np.expm1(df_init - 2)))))

    @property
    def scale(self) -> torch.Tensor:
        return torch.nn.functional.softplus(self.raw_scale)

    @property
    def df(self) -> torch.Tensor:
        return 2 + torch.nn.functional.softplus(self.raw_df)

    def forward(self, function_samples, *args, **kwargs):
        return torch.distributions.StudentT(self.df, function_samples, self.scale)

    def expected_log_prob(self, observations, function_dist, *args, **kwargs):
        f = function_dist.rsample(torch.Size([self.num_samples]))
        return self.forward(f).log_prob(observations).sum(-1).mean(0)


class BetaNoiseLikelihood(gpytorch.likelihoods.Likelihood):
    r"""Beta(mu phi, (1 - mu) phi) with mu = sigmoid(f) and precision phi learned (Var = mu (1 - mu) / (1 + phi)).

    The expectation over q(f) is a Monte Carlo average over num_samples draws.
    """

    def __init__(self, num_samples: int, precision_init: float = 10.0):
        super().__init__()
        self.num_samples = num_samples
        self.raw_precision = torch.nn.Parameter(torch.tensor(float(np.log(np.expm1(precision_init)))))

    @property
    def precision(self) -> torch.Tensor:
        return torch.nn.functional.softplus(self.raw_precision)

    def forward(self, function_samples, *args, **kwargs):
        mu = torch.sigmoid(function_samples).clamp(1e-6, 1 - 1e-6)
        return torch.distributions.Beta(mu * self.precision, (1 - mu) * self.precision)

    def expected_log_prob(self, observations, function_dist, *args, **kwargs):
        f = function_dist.rsample(torch.Size([self.num_samples]))
        return self.forward(f).log_prob(observations).sum(-1).mean(0)


def squeeze(v: np.ndarray, n: int) -> np.ndarray:
    r"""Values of [0, 1] moved into (0, 1): (v (n - 1) + 1/2) / n."""
    return (np.clip(v, 0, 1) * (n - 1) + 0.5) / n


def unsqueeze(v: np.ndarray, n: int) -> np.ndarray:
    r"""Inverse of squeeze, clipped to [0, 1]."""
    return np.clip((v * n - 0.5) / (n - 1), 0, 1)


def fit_latent_gp(X: np.ndarray, target: np.ndarray, likelihood, mean_init: np.ndarray, args, callback=None) -> tuple:
    r"""Maximize the ELBO of a LatentGP with one latent per column of target.

    Arguments:
        callback: Optional function (iteration, model, loss) called every args.log_every steps and at the end.

    Returns:
        model, likelihood (in eval mode) and the final loss (negative ELBO per station).
    """
    X, target = torch.as_tensor(X), torch.as_tensor(target)
    input_sigma = getattr(args, "input_sigma", False)
    num_inputs = X.shape[1] // 2 if input_sigma else X.shape[1]
    inducing_points = np.unique(X.numpy()[:, :num_inputs], axis=0)
    if input_sigma:  # the inducing points are exact inputs (no noise)
        inducing_points = np.concatenate([inducing_points, np.zeros_like(inducing_points)], axis=1)
    inducing_points = torch.as_tensor(inducing_points)
    priors = None
    if args.priors:
        lengthscale = args.lengthscale_prior if args.lengthscale_prior > 0 else np.sqrt(num_inputs)
        priors = (lengthscale, args.outputscale_prior, args.prior_width, args.outputscale_prior_type)
    model = LatentGP(inducing_points, target.shape[1], args.kernel, share_kernel=args.share_kernel == "trait", priors=priors,
                     input_sigma=input_sigma).double()
    likelihood = likelihood.double()
    model.mean_module.raw_constant.data.copy_(torch.as_tensor(mean_init))

    model.train(), likelihood.train()
    optimizer = torch.optim.Adam([*model.parameters(), *likelihood.parameters()], lr=args.lr)
    elbo = gpytorch.mlls.VariationalELBO(likelihood, model, num_data=len(X))
    for iteration in range(args.iterations):
        optimizer.zero_grad()
        loss = -elbo(model(X), target)
        loss.backward()
        optimizer.step()
        if callback is not None and (iteration % args.log_every == 0 or iteration == args.iterations - 1):
            callback(iteration, model, loss.item())

    model.eval(), likelihood.eval()
    return model, likelihood, loss.item()


def learning_curve(name: str, X_train, target_train, X_val, target_val, link):
    r"""Callback logging to WandB the loss and the R^2 of the posterior mean on training and validation.

    Arguments:
        name: Trait name, used as prefix of the WandB keys (each trait has its own iteration axis).
        link: Maps the latent mean (n, K) to the scale of the targets (softmax for compositions).
    """
    wandb.define_metric(f"{name}/*", step_metric=f"{name}/iteration")
    X_train, X_val = torch.as_tensor(X_train), torch.as_tensor(X_val)

    def callback(iteration: int, model, loss: float):
        model.eval()
        with torch.no_grad():
            pred_train, pred_val = (link(model(x).mean.numpy()) for x in (X_train, X_val))
        model.train()
        wandb.log({
            f"{name}/iteration": iteration,
            f"{name}/loss":      loss,
            f"{name}/r2_train":  block_r2(target_train, pred_train),
            f"{name}/r2_val":    block_r2(target_val, pred_val),
        })

    return callback


def log_lengthscales(name: str, model, features: list):
    r"""Final lengthscale of every input (mean over the latents) in the WandB summary. Short = the input matters."""
    lengthscale = model.covar_module.base_kernel.lengthscale.detach().numpy().reshape(-1, len(features)).mean(axis=0)
    for feature, value in zip(features, lengthscale):
        wandb.run.summary[f"{name}/lengthscale/{feature}"] = float(value)


def standardize_inputs(stats_X, X: np.ndarray, args) -> np.ndarray:
    r"""Standardized inputs; with --input_sigma, X is [values, sigmas] and the sigmas are divided by the same scale."""
    d = len(args.features)
    if not getattr(args, "input_sigma", False):
        return stats_X.standardize(X[:, :d])
    return np.concatenate([stats_X.standardize(X[:, :d]), X[:, d:] / stats_X.std], axis=1)


def fit_classifier(X_train, y_train, args, X_val=None, y_val=None) -> dict:
    r"""Fit one model per trait plus one for log(total).

    Arguments:
        X_val, y_val: Optional validation stations. If given and WandB is on, the learning curves
                      are logged (R^2 of the posterior mean on training and validation).

    Returns:
        The fitted models with their standardization, to be passed to predict_classifier, and
        "rows", the per-trait diagnostics (dispersion N, final loss).
    """
    comps, log_total = compositions(y_train)
    groups = input_groups(X_train)
    stats_X = Statistics().fit(X_train[:, : len(args.features)])
    Xs_train = standardize_inputs(stats_X, X_train, args)

    monitor = y_val is not None and args.wandb_mode != "disabled"
    if monitor:
        comps_true_val, log_total_true_val = compositions(y_val)
        Xs_monitor = standardize_inputs(stats_X, X_val, args)
        softmax = lambda f: np.exp(f - f.max(axis=-1, keepdims=True)) / np.exp(f - f.max(axis=-1, keepdims=True)).sum(axis=-1, keepdims=True)

    index_model = getattr(args, "index_model", "classifier")
    traits, indices, rows = {}, {}, []
    for name, p in comps.items():
        if name in OUTPUT_INDEPENDENT_VARIABLES and index_model != "classifier":
            # One GP on the index: Gaussian on logit(v), or Beta likelihood (see the module docstring)
            n = len(p)
            v = squeeze(p[:, :1], n)
            stats_i = None
            if index_model == "gaussian":
                stats_i = Statistics().fit(np.log(v / (1 - v)))
                target, likelihood_i, mean_init = stats_i.standardize(np.log(v / (1 - v))), gpytorch.likelihoods.MultitaskGaussianLikelihood(num_tasks=1), np.zeros(1)
            else:
                target, likelihood_i, mean_init = v, BetaNoiseLikelihood(args.mc_samples), np.log(v.mean(keepdims=True) / (1 - v.mean()))[0]
            callback = None
            if monitor:
                v_val = squeeze(comps_true_val[name][:, :1], n)
                if index_model == "gaussian":
                    callback = learning_curve(name, Xs_train, target, Xs_monitor, stats_i.standardize(np.log(v_val / (1 - v_val))), lambda f: f)
                else:
                    callback = learning_curve(name, Xs_train, target, Xs_monitor, v_val, lambda f: 1 / (1 + np.exp(-f)))
            model, likelihood_i, loss = fit_latent_gp(Xs_train, target, likelihood_i, mean_init=mean_init, args=args, callback=callback)
            precision = likelihood_i.precision.item() if index_model == "beta" else np.nan
            if monitor:
                log_lengthscales(name, model, args.features)
            indices[name] = (model, likelihood_i, stats_i, n)
            rows.append({"trait": name, "num_trials": np.nan, "precision": precision, "loss": loss})
            continue
        num_trials = args.trials if args.trials > 0 else dispersion(p, groups, args.max_trials)
        callback = learning_curve(name, Xs_train, p, Xs_monitor, comps_true_val[name], softmax) if monitor else None
        model, likelihood, loss = fit_latent_gp(
            Xs_train,
            p,
            SoftLabelLikelihood(num_trials, args.mc_samples, nugget=args.nugget, nugget_init=args.nugget_init),
            mean_init=np.log(np.clip(p.mean(axis=0), 1e-3, None)),
            args=args,
            callback=callback,
        )
        nugget = likelihood.nugget.item()
        if monitor:
            log_lengthscales(name, model, args.features)
            wandb.run.summary[f"{name}/nugget"] = nugget
        traits[name] = (model, likelihood, num_trials)
        rows.append({"trait": name, "num_trials": num_trials, "nugget": nugget, "loss": loss})

    # log(total): one latent GP with a Gaussian or Student-t likelihood, on the standardized scale
    stats_t = Statistics().fit(log_total[:, None])
    target = stats_t.standardize(log_total[:, None])
    callback = None
    if monitor:
        target_val = stats_t.standardize(log_total_true_val[:, None])
        callback = learning_curve("total_abundance", Xs_train, target, Xs_monitor, target_val, lambda f: f)
    model, likelihood, loss = fit_latent_gp(
        Xs_train,
        target,
        StudentTNoiseLikelihood(args.mc_samples) if args.abundance_likelihood == "studentt"
        else gpytorch.likelihoods.MultitaskGaussianLikelihood(num_tasks=1),
        mean_init=np.zeros(1),
        args=args,
        callback=callback,
    )
    df = likelihood.df.item() if args.abundance_likelihood == "studentt" else np.nan
    if monitor:
        log_lengthscales("total_abundance", model, args.features)
        wandb.run.summary["total_abundance/df"] = df
    rows.append({"trait": "total_abundance", "num_trials": np.nan, "df": df, "loss": loss})

    return {"stats_X": stats_X, "stats_t": stats_t, "traits": traits, "indices": indices, "total": (model, likelihood), "rows": rows}


def predict_classifier(fitted: dict, X_pred, args, rng, noise: bool = True) -> np.ndarray:
    r"""Sample the outputs at X_pred with the models of fit_classifier.

    The latent GPs are sampled jointly over the rows of X_pred, so for many rows (maps) call it
    on chunks: the marginal distribution of every row stays the same.

    Arguments:
        noise: If True, samples of observed stations (multinomial and Gaussian noise of the data);
               otherwise of the expected outputs, softmax(f) and exp(f) (uncertainty of the model).

    Returns:
        samples: (args.samples, n_pred, n_outputs) on the original scale.
    """
    Xs_pred = torch.as_tensor(standardize_inputs(fitted["stats_X"], X_pred, args))
    size = torch.Size([args.samples])

    comps_pred = {}
    for name, (model, likelihood, num_trials) in fitted["traits"].items():
        with torch.no_grad():
            f = likelihood.add_nugget(model(Xs_pred).sample(size))
            q = torch.softmax(f, dim=-1).numpy()
        q = q / q.sum(axis=-1, keepdims=True)
        comps_pred[name] = rng.multinomial(max(1, round(num_trials)), q) / max(1, round(num_trials)) if noise else q

    for name, (model, likelihood, stats_i, n) in fitted.get("indices", {}).items():
        with torch.no_grad():
            if stats_i is not None:  # Gaussian on logit(v)
                z = likelihood(model(Xs_pred)).sample(size) if noise else model(Xs_pred).sample(size)
                v = 1 / (1 + np.exp(-stats_i.unstandardize(z.numpy())))
            else:  # Beta
                f = model(Xs_pred).sample(size)
                v = (likelihood(f).sample() if noise else torch.sigmoid(f)).numpy()
        v = unsqueeze(v[..., 0], n)
        comps_pred[name] = np.stack([v, 1 - v], axis=-1)

    model, likelihood = fitted["total"]
    with torch.no_grad():
        if not noise:
            z = model(Xs_pred).sample(size)
        elif args.abundance_likelihood == "studentt":
            z = likelihood(model(Xs_pred).sample(size)).sample()
        else:
            z = likelihood(model(Xs_pred)).sample(size)
        log_total_pred = fitted["stats_t"].unstandardize(z.numpy())[..., 0]

    return assemble(comps_pred, log_total_pred)


def fit_predict_classifier(X_train, y_train, X_pred, args, rng, y_val=None) -> tuple[np.ndarray, list]:
    r"""fit_classifier then predict_classifier at X_pred.

    Arguments:
        y_val: Outputs of the first len(y_val) rows of X_pred, for the learning curves.

    Returns:
        samples: (num_samples, n_pred, n_outputs) on the original scale, noise of the data included.
        rows:    Per-trait diagnostics (dispersion N, final loss).
    """
    X_val = X_pred[: len(y_val)] if y_val is not None else None
    fitted = fit_classifier(X_train, y_train, args, X_val=X_val, y_val=y_val)
    return predict_classifier(fitted, X_pred, args, rng), fitted["rows"]


def station_predictions(samples: np.ndarray, y_true: np.ndarray, stations: np.ndarray, coords: np.ndarray) -> pd.DataFrame:
    r"""Prediction of every station and output, in long format, to map the errors.

    Besides the 55 outputs, adds what the maps show: total_abundance (sum of the first effect group)
    and the effect modalities as shares (<modality>_share = count / total).

    Arguments:
        samples:  (S, n, n_outputs) predictive samples of the n stations, noise of the data included.
        y_true:   (n, n_outputs) observed outputs.
        stations: (n,) index of the stations in the dataset.
        coords:   (n, 3) lat, lon, depth of the stations.

    Returns:
        One row per station and output: station, lat, lon, depth, output, observed, predicted (mean), q05, q95.
    """
    def derived(values: np.ndarray) -> dict:
        total = values[..., [INDEX[m] for m in next(iter(OUTPUT_EFFECT_GROUPS.values()))]].sum(axis=-1)
        fields = {name: values[..., INDEX[name]] for name in DATASET_OUTPUT_VARIABLES}
        fields["total_abundance"] = total
        for modalities in OUTPUT_EFFECT_GROUPS.values():
            for m in modalities:
                fields[f"{m}_share"] = values[..., INDEX[m]] / np.where(total > 0, total, np.nan)
        return fields

    observed, predicted = derived(y_true), derived(samples)
    frames = []
    for name in observed:
        low, high = np.nanpercentile(predicted[name], [5, 95], axis=0)
        frames.append(pd.DataFrame({
            "station": stations, "lat": coords[:, 0], "lon": coords[:, 1], "depth": coords[:, 2], "output": name,
            "observed": observed[name], "predicted": np.nanmean(predicted[name], axis=0), "q05": low, "q95": high,
        }))
    return pd.concat(frames, ignore_index=True)


def wandb_table(df: pd.DataFrame) -> wandb.Table:
    r"""A DataFrame (index and possibly two-level columns) as a WandB table."""
    df = df.copy()
    df.columns = ["/".join(c) if isinstance(c, tuple) else str(c) for c in df.columns]
    return wandb.Table(dataframe=df.reset_index())


# ===================
#        MAIN
# ===================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="One variational GP classifier per trait, softmax likelihood.")
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    parser.add_argument("--kernel", default="rbf", choices=["rbf", "matern"], help="Kernel over the inputs (ARD).")
    parser.add_argument("--share_kernel", default="modality", choices=["modality", "trait"], help="Lengthscales per modality, or shared by the modalities of a trait.")
    parser.add_argument("--nugget", action="store_true", help="Learned per-station offset on the latents (overdispersion).")
    parser.add_argument("--nugget_init", type=float, default=0.5, help="Initial value of the nugget tau.")
    parser.add_argument("--priors", action="store_true", help="Log-normal priors on lengthscales and amplitudes (MAP instead of maximum likelihood).")
    parser.add_argument("--lengthscale_prior", type=float, default=0, help="Median of the lengthscale prior, on standardized inputs (0 = sqrt(#inputs)).")
    parser.add_argument("--outputscale_prior", type=float, default=1.0, help="Median of the amplitude (latent variance) prior.")
    parser.add_argument("--outputscale_prior_type", default="lognormal", choices=["lognormal", "exponential"], help="Amplitude prior: log-normal around --outputscale_prior, or exponential with that mean (allows flat functions).")
    parser.add_argument("--prior_width", type=float, default=0.5, help="Log-standard deviation of the priors (smaller = stronger).")
    parser.add_argument("--abundance_likelihood", default="gaussian", choices=["gaussian", "studentt"], help="Likelihood of log(total abundance).")
    parser.add_argument("--index_model", default="classifier", choices=["classifier", "gaussian", "beta"], help="Model of de, mi, ir, dep: two-class classifier, GP on logit(v) with Gaussian noise, or Beta likelihood.")
    parser.add_argument("--features", nargs="+", default=DATASET_INPUT_FEATURES, help="Input features (default DATASET_INPUT_FEATURES).")
    parser.add_argument("--train_run", type=str, nargs="?", const=str(PATH_RUN_FEATURES_TRAIN), default=None,
                        help="Decadal features of the HR run (build_run_features.py; ECE_hist if no path): train on them.")
    parser.add_argument("--input_sigma", action="store_true", help="With --train_run: classifier with the year-to-year sigma of the inputs (expected kernel).")
    parser.add_argument("--trials", type=float, default=0, help="Dispersion N of every trait (0 = estimated from replicates).")
    parser.add_argument("--max_trials", type=float, default=1000, help="Upper bound of the estimated N.")
    parser.add_argument("--iterations", type=int, default=500, help="Adam steps on the ELBO.")
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--mc_samples", type=int, default=16, help="Monte Carlo samples of the expected log-likelihood.")
    parser.add_argument("--samples", type=int, default=1000, help="Predictive samples per station.")
    parser.add_argument("--final", action="store_true", help="Train on all stations outside test fold 0 and evaluate on it (once, frozen configuration).")
    parser.add_argument("--r_validation", type=int, default=3)
    parser.add_argument("--k_validation", type=int, default=5)
    parser.add_argument("--k_test", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1, help="Seed of the splits and of the sampling.")
    parser.add_argument("--shuffle", action="store_true", help="Shuffle the outputs across stations (sanity check, R^2 should drop to about 0).")
    parser.add_argument("--ceiling", type=str, default="ceiling.csv_traits.csv", help="Per-trait ceiling from run_ceiling.py.")
    parser.add_argument("--output", "-o", type=str, default="gp_classifier", help="Prefix of the CSV outputs.")
    parser.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)), help="CPU threads of torch.")
    parser.add_argument("--wandb_mode", default="disabled", choices=["online", "offline", "disabled"])
    parser.add_argument("--wandb_project", default="GP-Classifier")
    parser.add_argument("--wandb_team", default="benthicAI")
    parser.add_argument("--log_every", type=int, default=10, help="Steps between two points of the learning curves.")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    # Same steps as training() up to the split
    ds = xr.open_zarr(PATH_DATASET_TRAIN_VAL)
    y = from_zarr_to_numpy(ds, DATASET_OUTPUT_VARIABLES)
    check_output_groups(y)
    if args.train_run:
        # Inputs of the HR run only: features of the nearest wet cell; folds from the cells of the run
        coords = torch.load(PATH_DATASET_COORDINATES, weights_only=True).numpy()
        X, S, cells = run_station_features(args.train_run, args.features, coords)
        groups = input_groups(cells[:, None])
        print(f"{len(np.unique(groups))} groups of stations (cells of the run)")
        if args.input_sigma:
            X = np.concatenate([X, S], axis=1)
            print("Classifier with the year-to-year sigma of the inputs (median sigma / spread across stations: "
                  + ", ".join(f"{f} {r:.2f}" for f, r in zip(args.features, np.median(S, axis=0) / X[:, : len(args.features)].std(axis=0))) + ")")
        print()
    else:
        if args.input_sigma:
            raise ValueError("--input_sigma needs --train_run")
        X = from_zarr_to_numpy(ds, DATASET_INPUT_VARIABLES)
        X = select_features(X, input_feature_names(ds, DATASET_INPUT_VARIABLES), args.features)
        groups = input_groups(X)

    # Sanity check: whole output rows are shuffled, so they no longer match their inputs
    if args.shuffle:
        y = y[rng.permutation(len(y))]
        print("Outputs shuffled across stations: R^2 should be about 0.\n")

    split = dict(
        groups=groups,
        r_validation=args.r_validation,
        k_validation=args.k_validation,
        k_test=args.k_test,
        seed_validation=args.seed,
        seed_test=args.seed,
    )
    X_train, y_train, X_val, y_val, X_test, y_test, _, coords_val, coords_test = get_datasets(X, y, **split)
    # Same split applied to the station indices (folds depend only on the groups and seeds), to save predictions per station
    _, _, idx_val, _, idx_test, _, _, _, _ = get_datasets(np.arange(len(X))[:, None], y, **split)
    idx_val, idx_test = [i[:, 0] for i in idx_val], [i[:, 0] for i in idx_test]

    # Final evaluation: one fit on everything outside test fold 0, which plays the validation fold
    if args.final:
        X_train, y_train = [np.concatenate([X_train[0], X_val[0]])], [np.concatenate([y_train[0], y_val[0]])]
        X_val, y_val = [X_test[0]], [y_test[0]]
        idx_val, coords_val = [idx_test[0]], [coords_test[0]]
        args.r_validation, args.k_validation = 1, 1
        print(f"FINAL: trained on {len(X_train[0])} stations, evaluated on test fold 0 ({len(X_val[0])} stations)\n")

    d = len(args.features)
    print(f"{len(X)} stations, {d} inputs{' (with sigma)' if args.input_sigma else ''}, {len(DATASET_OUTPUT_VARIABLES)} outputs")
    print(f"{len(X_train)} folds ({args.r_validation} x {args.k_validation}), models: {', '.join(args.models)}\n")

    results = {m: [] for m in args.models}
    fold_rows, trait_rows, train_outputs, train_traits, predictions = [], [], [], [], []

    wandb_kwargs = dict(mode=args.wandb_mode, project=args.wandb_project, entity=args.wandb_team, group=args.output)

    for k in range(len(X_train)):
        # Predicting the validation and the training stations at once, the latter to measure memorization
        X_pred, n_val = np.concatenate([X_val[k], X_train[k]]), len(X_val[k])
        run = wandb.init(name=f"{args.output}_fold{k}", config={**vars(args), "fold": k}, **wandb_kwargs)

        for name in args.models:
            start = time.time()
            if name == "sklearn":
                # Values only: the sklearn GP is the reference without sigma
                stats_X, stats_y = Statistics().fit(X_train[k][:, :d]), Statistics().fit(y_train[k])
                samples = stats_y.unstandardize(
                    fit_predict_sklearn(
                        stats_X.standardize(X_train[k][:, :d]), stats_y.standardize(y_train[k]), stats_X.standardize(X_pred[:, :d]), args, rng
                    )
                )
            else:
                samples, rows = fit_predict_classifier(X_train[k], y_train[k], X_pred, args, rng, y_val=y_val[k])
                trait_rows += [{"fold": k, **row} for row in rows]

            results[name].append(evaluate(samples[:, :n_val], y_val[k]))
            predictions.append(
                station_predictions(samples[:, :n_val], y_val[k], idx_val[k], coords_val[k]).assign(
                    model=name, repetition=k // args.k_validation, fold=k
                )
            )
            outputs, traits = pooled_metrics([evaluate(samples[:, n_val:], y_train[k])])
            train_outputs.append(outputs.assign(model=name, fold=k).reset_index())
            train_traits.append(traits.assign(model=name, fold=k).reset_index())

            # Final metrics of the fold in the WandB summary
            val_outputs, val_traits = pooled_metrics([results[name][-1]])
            for trait in val_traits.index:
                run.summary[f"{name}/{trait}/r2_val"] = float(val_traits.loc[trait, "r2"])
                run.summary[f"{name}/{trait}/r2_train"] = float(traits.loc[trait, "r2"])
            for metric in ("r2", "coverage90", "width90_norm", "crps_norm"):
                run.summary[f"{name}/overall/{metric}_val"] = float(val_outputs[metric].median())

            fold_rows.append({"model": name, "fold": k, "seconds": time.time() - start})
            print(f"fold {k:2d}  {name:10s}  ({time.time() - start:.0f} s)", flush=True)

        run.finish()

    # Pooling the validation folds of every repetition, so each station is predicted once
    tables_outputs, tables_traits = [], []
    for name, folds in results.items():
        for r in range(args.r_validation):
            outputs, traits = pooled_metrics(folds[r * args.k_validation : (r + 1) * args.k_validation])
            tables_outputs.append(outputs.assign(model=name, repetition=r).reset_index())
            tables_traits.append(traits.assign(model=name, repetition=r).reset_index())

    outputs = pd.concat(tables_outputs, ignore_index=True)
    traits = pd.concat(tables_traits, ignore_index=True)
    train_outputs = pd.concat(train_outputs, ignore_index=True)
    train_traits = pd.concat(train_traits, ignore_index=True)
    folds = pd.DataFrame(fold_rows)
    diagnostics = pd.DataFrame(trait_rows)

    outputs.to_csv(f"{args.output}_outputs.csv", index=False)
    traits.to_csv(f"{args.output}_traits.csv", index=False)
    train_outputs.to_csv(f"{args.output}_train_outputs.csv", index=False)
    train_traits.to_csv(f"{args.output}_train_traits.csv", index=False)
    folds.to_csv(f"{args.output}_folds.csv", index=False)
    diagnostics.to_csv(f"{args.output}_diagnostics.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(f"{args.output}_predictions.csv", index=False)

    # Summary: per-trait R^2 (mean over repetitions) next to the ceiling and the dispersion
    summary = traits.pivot_table(index="trait", columns="model", values="r2", aggfunc="mean")[args.models]
    if Path(args.ceiling).exists():
        summary.insert(0, "ceiling", pd.read_csv(args.ceiling, index_col="trait")["r2_max"])
    if {"sklearn", "classifier"} <= set(args.models):
        wins = traits.pivot_table(index=["trait", "repetition"], columns="model", values="r2")
        summary["clf - skl"] = summary["classifier"] - summary["sklearn"]
        summary["clf wins"] = (wins["classifier"] > wins["sklearn"]).groupby("trait").sum().astype(str) + f"/{args.r_validation}"
    if not diagnostics.empty:
        summary["N"] = diagnostics.groupby("trait")["num_trials"].median()
        if args.nugget:
            summary["nugget"] = diagnostics.groupby("trait")["nugget"].median()

    print("\nPer-trait R^2 on validation (mean over repetitions; N = median estimated dispersion, nugget = median tau)")
    print(summary.sort_values(args.models[-1]).round(3).to_string())

    # Memorization: training R^2 (mean over folds) next to validation R^2
    val_r2 = traits.groupby(["trait", "model"])["r2"].mean().unstack()[args.models]
    train_r2 = train_traits.groupby(["trait", "model"])["r2"].mean().unstack()[args.models]
    memorization = pd.concat({"val": val_r2, "train": train_r2, "gap": train_r2 - val_r2}, axis=1).swaplevel(axis=1)
    memorization = memorization[[(m, c) for m in args.models for c in ("val", "train", "gap")]]
    print("\nPer-trait R^2, validation vs training (a large gap means the training stations are learned by heart)")
    print(memorization.sort_values((args.models[-1], "val")).round(3).to_string())

    # Uncertainty: 90% interval width relative to the spread of the data, and its coverage
    by_trait = outputs.assign(trait=outputs["output"].map(OUTPUT_TRAIT))
    uncertainty = by_trait.groupby(["trait", "model"])[["width90_norm", "coverage90"]].mean().unstack()
    uncertainty = uncertainty.swaplevel(axis=1)[[(m, c) for m in args.models for c in ("width90_norm", "coverage90")]]
    print("\nPer-trait uncertainty: 90% interval width / std of the data, and coverage (target 0.90)")
    print(uncertainty.round(3).to_string())

    overall = outputs.groupby("model")[["r2", "coverage90", "width90_norm", "crps_norm"]].mean()
    overall.insert(1, "r2_median", outputs.groupby("model")["r2"].median())
    overall.insert(2, "r2_train_median", train_outputs.groupby("model")["r2"].median())
    overall["seconds/fold"] = folds.groupby("model")["seconds"].mean()
    print("\nOver outputs (coverage target 0.90, narrower width at the same coverage is better, lower CRPS is better)")
    print(overall.loc[args.models].round(3).to_string())

    # Summary tables of all folds in one last WandB run
    run = wandb.init(name=f"{args.output}_summary", config=vars(args), **wandb_kwargs)
    run.log({
        "summary/r2_val":       wandb_table(summary),
        "summary/memorization": wandb_table(memorization),
        "summary/uncertainty":  wandb_table(uncertainty),
        "summary/overall":      wandb_table(overall.loc[args.models]),
    })
    run.finish()
