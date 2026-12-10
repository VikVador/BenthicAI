r"""The trait model: one Gaussian-process model per trait, and the reference sklearn GP.

Every trait is modelled on its own:
    - proportion traits (K modalities summing to 1) and effect traits (K modalities divided by the
      station total): a GP classifier, K latent GPs f_1..f_K and the expected composition q = softmax(f),
      with a soft-label multinomial likelihood
          log p(p | f) = N * sum_k p_k log q_k + const,
      so a modality at 0% simply adds nothing (no zero replacement). The dispersion N is estimated per
      trait from the stations sharing their inputs: sum_k Var_within(p_k) = sum_k q_k (1 - q_k) / N;
    - indices de, mi, ir, dep (scaled to [0, 1]): one GP with a Beta likelihood, mean sigmoid(f) and
      precision phi learned. Values are first squeezed into (0, 1) as (v (n - 1) + 1/2) / n (Smithson &
      Verkuilen 2006) and mapped back after;
    - total abundance (the station total of the effect traits): one GP on standardized log(total) with
      a Gaussian likelihood.

All GPs share the configuration CONFIG: RBF kernel with one lengthscale per input (ARD), shared by the
modalities of a trait, times an amplitude per latent; a log-normal prior on the lengthscales (median
sqrt(number of inputs) on standardized inputs, log-sd 0.5) and an exponential prior on the amplitudes
(mean 1, so a trait without signal can become flat); one constant mean per latent. Hyperparameters are
MAP estimates. Inference is variational with all distinct training inputs as fixed inducing points (no
sparse approximation); the expected log-likelihood is a Monte Carlo average; Adam on the ELBO.
"""

import gpytorch
import numpy as np
import torch

from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

# isort: split
from benthic.data.const import (
    DATASET_OUTPUT_VARIABLES,
    OUTPUT_EFFECT_GROUPS,
    OUTPUT_INDEPENDENT_VARIABLES,
    OUTPUT_PROPORTION_GROUPS,
)
from benthic.data.dataset import input_groups
from benthic.data.tools import Statistics, check_output_groups

# fmt: off
CONFIG = dict(
    iterations   = 500,    # Adam steps on the ELBO
    lr           = 0.05,   # learning rate of Adam
    mc_samples   = 16,     # Monte Carlo samples of the expected log-likelihood
    prior_width  = 0.5,    # log-standard deviation of the lengthscale prior
    outputscale  = 1.0,    # mean of the exponential prior on the amplitudes
    max_trials   = 1000.0, # upper bound of the estimated dispersion N
)
# fmt: on

INDEX = {name: i for i, name in enumerate(DATASET_OUTPUT_VARIABLES)}

# Output columns of every trait, and the trait of every output
TRAIT_OUTPUTS = {**OUTPUT_PROPORTION_GROUPS, **OUTPUT_EFFECT_GROUPS, **{v: [v] for v in OUTPUT_INDEPENDENT_VARIABLES}}
OUTPUT_TRAIT = {output: trait for trait, outputs in TRAIT_OUTPUTS.items() for output in outputs}


# ===================
#       TARGETS
# ===================
def compositions(y: np.ndarray) -> tuple[dict, np.ndarray]:
    r"""Split the outputs into one composition (n, K) per trait (indices as [v, 1 - v]), and log(total) (n,)."""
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


def squeeze(v: np.ndarray, n: int) -> np.ndarray:
    r"""Values of [0, 1] moved into (0, 1): (v (n - 1) + 1/2) / n."""
    return (np.clip(v, 0, 1) * (n - 1) + 0.5) / n


def unsqueeze(v: np.ndarray, n: int) -> np.ndarray:
    r"""Inverse of squeeze, clipped to [0, 1]."""
    return np.clip((v * n - 0.5) / (n - 1), 0, 1)


# ===================
#        MODEL
# ===================
class LatentGP(gpytorch.models.ApproximateGP):
    r"""num_latents GPs, variational with inducing points fixed at the inputs.

    The latents share one set of ARD lengthscales (log-normal prior around lengthscale); each has its own
    amplitude (exponential prior with mean outputscale) and constant mean. Hyperparameters start at the
    prior medians.
    """

    def __init__(self, inducing_points: torch.Tensor, num_latents: int, lengthscale: float, outputscale: float, width: float):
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

        base = gpytorch.kernels.RBFKernel(
            ard_num_dims=inducing_points.shape[1],
            lengthscale_prior=gpytorch.priors.LogNormalPrior(float(np.log(lengthscale)), width),
        )
        self.mean_module = gpytorch.means.ConstantMean(batch_shape=batch)
        self.covar_module = gpytorch.kernels.ScaleKernel(
            base, batch_shape=batch, outputscale_prior=gpytorch.priors.GammaPrior(1.0, 1.0 / outputscale)
        )
        self.covar_module.base_kernel.lengthscale = lengthscale
        self.covar_module.outputscale = outputscale

    def forward(self, x):
        return gpytorch.distributions.MultivariateNormal(self.mean_module(x), self.covar_module(x))


class SoftLabelLikelihood(gpytorch.likelihoods.Likelihood):
    r"""Multinomial with num_trials trials and fractional counts: N * sum_k p_k log softmax(f)_k.

    The expectation over q(f) is a Monte Carlo average over num_samples draws.
    """

    def __init__(self, num_trials: float, num_samples: int):
        super().__init__()
        self.num_trials, self.num_samples = num_trials, num_samples

    def forward(self, function_samples, *args, **kwargs):
        return torch.distributions.Categorical(logits=function_samples)

    def expected_log_prob(self, observations, function_dist, *args, **kwargs):
        f = function_dist.rsample(torch.Size([self.num_samples]))
        return self.num_trials * (observations * torch.log_softmax(f, dim=-1)).sum(dim=-1).mean(dim=0)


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


def fit_latent_gp(X: np.ndarray, target: np.ndarray, likelihood, mean_init: np.ndarray, iterations: int) -> tuple:
    r"""Maximize the ELBO (with the priors) of a LatentGP with one latent per column of target.

    Returns:
        model, likelihood (in eval mode) and the final loss (negative ELBO per station).
    """
    X, target = torch.as_tensor(X), torch.as_tensor(target)
    inducing_points = torch.as_tensor(np.unique(X.numpy(), axis=0))
    model = LatentGP(
        inducing_points, target.shape[1], lengthscale=np.sqrt(X.shape[1]), outputscale=CONFIG["outputscale"], width=CONFIG["prior_width"]
    ).double()
    likelihood = likelihood.double()
    model.mean_module.raw_constant.data.copy_(torch.as_tensor(mean_init))

    model.train(), likelihood.train()
    optimizer = torch.optim.Adam([*model.parameters(), *likelihood.parameters()], lr=CONFIG["lr"])
    elbo = gpytorch.mlls.VariationalELBO(likelihood, model, num_data=len(X))
    for _ in range(iterations):
        optimizer.zero_grad()
        loss = -elbo(model(X), target)
        loss.backward()
        optimizer.step()

    model.eval(), likelihood.eval()
    return model, likelihood, loss.item()


def lengthscales(model) -> np.ndarray:
    r"""Fitted ARD lengthscales (one per input) of a LatentGP. Short = the trait responds strongly to the input."""
    return model.covar_module.base_kernel.lengthscale.detach().numpy().ravel()


def fit_classifier(X_train: np.ndarray, y_train: np.ndarray, iterations: int = CONFIG["iterations"]) -> dict:
    r"""Fit one model per trait plus one for log(total).

    Arguments:
        X_train: (n, d) inputs, on their original scale (standardized here with the training statistics).
        y_train: (n, n_outputs) outputs, ordered as DATASET_OUTPUT_VARIABLES.

    Returns:
        The fitted models with their standardization, to be passed to predict_classifier, and "rows", the
        per-trait diagnostics (dispersion N, Beta precision, final loss, lengthscales).
    """
    comps, log_total = compositions(y_train)
    groups = input_groups(X_train)
    stats_X = Statistics().fit(X_train)
    Xs_train = stats_X.standardize(X_train)

    traits, indices, rows = {}, {}, []
    for name, p in comps.items():
        if name in OUTPUT_INDEPENDENT_VARIABLES:
            # One GP with a Beta likelihood on the squeezed index
            n = len(p)
            v = squeeze(p[:, :1], n)
            model, likelihood, loss = fit_latent_gp(
                Xs_train, v, BetaNoiseLikelihood(CONFIG["mc_samples"]), mean_init=np.log(v.mean(keepdims=True) / (1 - v.mean()))[0], iterations=iterations
            )
            indices[name] = (model, likelihood, n)
            rows.append({"trait": name, "num_trials": np.nan, "precision": likelihood.precision.item(), "loss": loss, "lengthscales": lengthscales(model)})
            continue
        num_trials = dispersion(p, groups, CONFIG["max_trials"])
        model, likelihood, loss = fit_latent_gp(
            Xs_train, p, SoftLabelLikelihood(num_trials, CONFIG["mc_samples"]), mean_init=np.log(np.clip(p.mean(axis=0), 1e-3, None)), iterations=iterations
        )
        traits[name] = (model, likelihood, num_trials)
        rows.append({"trait": name, "num_trials": num_trials, "precision": np.nan, "loss": loss, "lengthscales": lengthscales(model)})

    # log(total): one latent GP with a Gaussian likelihood, on the standardized scale
    stats_t = Statistics().fit(log_total[:, None])
    model, likelihood, loss = fit_latent_gp(
        Xs_train, stats_t.standardize(log_total[:, None]), gpytorch.likelihoods.MultitaskGaussianLikelihood(num_tasks=1), mean_init=np.zeros(1), iterations=iterations
    )
    rows.append({"trait": "total_abundance", "num_trials": np.nan, "precision": np.nan, "loss": loss, "lengthscales": lengthscales(model)})

    return {"stats_X": stats_X, "stats_t": stats_t, "traits": traits, "indices": indices, "total": (model, likelihood), "rows": rows}


def predict_classifier(fitted: dict, X_pred: np.ndarray, samples: int, rng: np.random.Generator, noise: bool = True) -> np.ndarray:
    r"""Sample the outputs at X_pred with the models of fit_classifier.

    The latent GPs are sampled jointly over the rows of X_pred, so for many rows (maps) call it on
    chunks: the marginal distribution of every row stays the same.

    Arguments:
        noise: If True, samples of observed stations (multinomial, Beta and Gaussian noise of the data);
               otherwise of the expected outputs, softmax(f), sigmoid(f) and exp(f) (uncertainty of the model).

    Returns:
        samples: (samples, n_pred, n_outputs) on the original scale.
    """
    Xs_pred = torch.as_tensor(fitted["stats_X"].standardize(X_pred))
    size = torch.Size([samples])

    comps_pred = {}
    for name, (model, _, num_trials) in fitted["traits"].items():
        with torch.no_grad():
            q = torch.softmax(model(Xs_pred).sample(size), dim=-1).numpy()
        q = q / q.sum(axis=-1, keepdims=True)
        trials = max(1, round(num_trials))
        comps_pred[name] = rng.multinomial(trials, q) / trials if noise else q

    for name, (model, likelihood, n) in fitted["indices"].items():
        with torch.no_grad():
            f = model(Xs_pred).sample(size)
            v = (likelihood(f).sample() if noise else torch.sigmoid(f)).numpy()
        v = unsqueeze(v[..., 0], n)
        comps_pred[name] = np.stack([v, 1 - v], axis=-1)

    model, likelihood = fitted["total"]
    with torch.no_grad():
        z = likelihood(model(Xs_pred)).sample(size) if noise else model(Xs_pred).sample(size)
        log_total_pred = fitted["stats_t"].unstandardize(z.numpy())[..., 0]

    return assemble(comps_pred, log_total_pred)


# ===================
#      REFERENCE
# ===================
def fit_predict_sklearn(X_train: np.ndarray, y_train: np.ndarray, X_pred: np.ndarray, samples: int, rng: np.random.Generator) -> np.ndarray:
    r"""Reference model: one sklearn GP (constant x RBF-ARD + white noise) on all the standardized outputs.

    It ignores the structure of the traits (shares can be negative or not sum to 1). Predictions are
    independent Gaussian samples (samples, n_pred, n_outputs) on the original scale.
    """
    stats_X, stats_y = Statistics().fit(X_train), Statistics().fit(y_train)
    gpr = GaussianProcessRegressor(kernel=ConstantKernel() * RBF(np.ones(X_train.shape[1])) + WhiteKernel(), n_restarts_optimizer=0)
    gpr.fit(stats_X.standardize(X_train), stats_y.standardize(y_train))
    mean, std = gpr.predict(stats_X.standardize(X_pred), return_std=True)
    if std.ndim == 1:
        std = np.repeat(std[:, None], mean.shape[1], axis=1)
    return stats_y.unstandardize(mean + std * rng.standard_normal((samples,) + mean.shape))
