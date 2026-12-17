r"""The Gaussian-process model: one variational GP per trait (GPyTorch).

Every trait is modelled on its own (benthic/data/traits.py):
    - compositions (8 proportion and 4 effect traits): K latent GPs f_1..f_K, expected shares q = softmax(f),
      soft-label multinomial likelihood log p(p | f) = N sum_k p_k log q_k + const. The dispersion N is
      estimated per trait from the stations sharing their inputs: sum_k Var_within(p_k) = sum_k q_k (1 - q_k) / N;
    - indices (de, mi, ir, dep): one GP, Beta likelihood with mean sigmoid(f) and a learned precision. Values
      are squeezed into (0, 1) as (v (n - 1) + 1/2) / n (Smithson & Verkuilen 2006) and mapped back after;
    - total abundance: one GP on standardized log(total), Gaussian likelihood.

All GPs: RBF kernel with one lengthscale per input (ARD), shared by the latents of a trait, times an amplitude
per latent; log-normal prior on the lengthscales (median sqrt(d) on standardized inputs, log-sd 0.5),
exponential prior on the amplitudes (mean 1); one constant mean per latent. Variational inference with all
distinct training inputs as fixed inducing points; Monte Carlo expected log-likelihood; Adam on the ELBO.

Predictions are of the expected targets (shares softmax(f), index sigmoid(f), log(total) f): their mean and
standard deviation over the posterior samples of f, i.e. the uncertainty of the model, without the noise of
the observations.
"""

import gpytorch
import numpy as np
import torch

# isort: split
from benthic.data.tools import Statistics
from benthic.data.traits import KIND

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


# ===================
#       TOOLS
# ===================
def identical_rows(X: np.ndarray) -> np.ndarray:
    r"""Label of every row, equal for identical rows (stations of the same cell)."""
    labels = {}
    return np.array([
        labels.setdefault(row.tobytes(), len(labels)) for row in np.ascontiguousarray(X)
    ])


def dispersion(p: np.ndarray, groups: np.ndarray, max_trials: float) -> float:
    r"""Number of trials N of a multinomial matching the spread of the shares within groups of identical inputs.

    For a multinomial, sum_k Var(p_k) = sum_k q_k (1 - q_k) / N, with q the group mean. Falls back to
    max_trials when there is no spread (or no replicated group).
    """
    members = [m for m in (np.where(groups == g)[0] for g in np.unique(groups)) if len(m) > 1]
    if not members:
        return max_trials
    var_within = sum(((p[m] - p[m].mean(axis=0)) ** 2).sum() for m in members) / sum(
        len(m) - 1 for m in members
    )
    q = np.concatenate([
        np.repeat(p[m].mean(axis=0, keepdims=True), len(m), axis=0) for m in members
    ])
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
    r"""num_latents variational GPs with inducing points fixed at the inputs, sharing their ARD lengthscales."""

    def __init__(
        self,
        inducing_points: torch.Tensor,
        num_latents: int,
        lengthscale: float,
        outputscale: float,
        width: float,
    ):
        batch = torch.Size([num_latents])
        distribution = gpytorch.variational.CholeskyVariationalDistribution(
            len(inducing_points), batch_shape=batch
        )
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
            base,
            batch_shape=batch,
            outputscale_prior=gpytorch.priors.GammaPrior(1.0, 1.0 / outputscale),
        )
        self.covar_module.base_kernel.lengthscale = lengthscale
        self.covar_module.outputscale = outputscale

    def forward(self, x):
        return gpytorch.distributions.MultivariateNormal(self.mean_module(x), self.covar_module(x))


class SoftLabelLikelihood(gpytorch.likelihoods.Likelihood):
    r"""Multinomial with num_trials trials and fractional counts: N sum_k p_k log softmax(f)_k."""

    def __init__(self, num_trials: float, num_samples: int):
        super().__init__()
        self.num_trials, self.num_samples = num_trials, num_samples

    def forward(self, function_samples, *args, **kwargs):
        return torch.distributions.Categorical(logits=function_samples)

    def expected_log_prob(self, observations, function_dist, *args, **kwargs):
        f = function_dist.rsample(torch.Size([self.num_samples]))
        return self.num_trials * (observations * torch.log_softmax(f, dim=-1)).sum(dim=-1).mean(
            dim=0
        )


class BetaNoiseLikelihood(gpytorch.likelihoods.Likelihood):
    r"""Beta(mu phi, (1 - mu) phi) with mu = sigmoid(f) and a learned precision phi."""

    def __init__(self, num_samples: int, precision_init: float = 10.0):
        super().__init__()
        self.num_samples = num_samples
        self.raw_precision = torch.nn.Parameter(
            torch.tensor(float(np.log(np.expm1(precision_init))))
        )

    @property
    def precision(self) -> torch.Tensor:
        return torch.nn.functional.softplus(self.raw_precision)

    def forward(self, function_samples, *args, **kwargs):
        mu = torch.sigmoid(function_samples).clamp(1e-6, 1 - 1e-6)
        return torch.distributions.Beta(mu * self.precision, (1 - mu) * self.precision)

    def expected_log_prob(self, observations, function_dist, *args, **kwargs):
        f = function_dist.rsample(torch.Size([self.num_samples]))
        return self.forward(f).log_prob(observations).sum(-1).mean(0)


def fit_latent_gp(
    X: np.ndarray, target: np.ndarray, likelihood, mean_init: np.ndarray, iterations: int
):
    r"""Maximize the ELBO (with the priors) of a LatentGP with one latent per column of target."""
    X, target = torch.as_tensor(X), torch.as_tensor(target)
    inducing_points = torch.as_tensor(np.unique(X.numpy(), axis=0))
    model = LatentGP(
        inducing_points,
        target.shape[1],
        lengthscale=np.sqrt(X.shape[1]),
        outputscale=CONFIG["outputscale"],
        width=CONFIG["prior_width"],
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
    return model, likelihood


# ===================
#     FIT, PREDICT
# ===================
def fit(X: np.ndarray, T: dict, iterations: int = CONFIG["iterations"]) -> dict:
    r"""Fit one GP per trait.

    Arguments:
        X: (n, d) inputs on their original scale (standardized here with the training statistics).
        T: {trait: (n, K)} targets (benthic/data/traits.py).

    Returns:
        The fitted models, to be passed to predict.
    """
    stats = Statistics().fit(X)
    Xs = stats.standardize(X)
    groups = identical_rows(X)
    fitted = {"stats": stats, "traits": {}}

    for trait, t in T.items():
        if KIND[trait] == "composition":
            trials = dispersion(t, groups, CONFIG["max_trials"])
            mean_init = np.log(np.clip(t.mean(axis=0), 1e-3, None))
            model, _ = fit_latent_gp(
                Xs, t, SoftLabelLikelihood(trials, CONFIG["mc_samples"]), mean_init, iterations
            )
            fitted["traits"][trait] = (model, None)
        elif KIND[trait] == "index":
            n = len(t)
            v = squeeze(t, n)
            mean_init = np.log(v.mean(keepdims=True) / (1 - v.mean()))[0]
            model, _ = fit_latent_gp(
                Xs, v, BetaNoiseLikelihood(CONFIG["mc_samples"]), mean_init, iterations
            )
            fitted["traits"][trait] = (model, n)
        else:
            scale = Statistics().fit(t)
            likelihood = gpytorch.likelihoods.MultitaskGaussianLikelihood(num_tasks=1)
            model, _ = fit_latent_gp(Xs, scale.standardize(t), likelihood, np.zeros(1), iterations)
            fitted["traits"][trait] = (model, scale)
    return fitted


def predict(
    fitted: dict,
    X: np.ndarray,
    samples: int = 256,
    chunk: int = 2000,
    seed: int = 0,
    abundance: bool = False,
) -> dict:
    r"""Mean and standard deviation of the expected targets at X.

    The latents are sampled from their posterior marginals at every row (the mean and the standard deviation
    of a row do not depend on the other rows), in chunks of rows to bound the memory.

    Arguments:
        X:       (m, d) inputs on their original scale.
        samples:   Posterior samples of the latents per row.
        abundance: If True, adds "abundance": the mean and sd of the total abundance itself, exp(log(total)).

    Returns:
        {trait: (mean (m, K), sd (m, K))} of the shares, the index, or log(total).
    """
    generator = torch.Generator().manual_seed(seed)
    Xs = torch.as_tensor(fitted["stats"].standardize(X))
    out = {}
    for trait, (model, extra) in fitted["traits"].items():
        means, sds, raw_means, raw_sds = [], [], [], []
        for start in range(0, len(Xs), chunk):
            with torch.no_grad():
                dist = model(Xs[start : start + chunk])
                mu, sd = dist.mean, dist.variance.clamp_min(0).sqrt()
                eps = torch.randn((samples, *mu.shape), generator=generator, dtype=mu.dtype)
                f = (mu + sd * eps).numpy()
            if KIND[trait] == "composition":
                values = np.exp(f - f.max(axis=-1, keepdims=True))
                values /= values.sum(axis=-1, keepdims=True)
            elif KIND[trait] == "index":
                values = unsqueeze(1 / (1 + np.exp(-f)), extra)
            else:
                values = extra.unstandardize(f)
            means.append(values.mean(axis=0))
            sds.append(values.std(axis=0))
            if KIND[trait] == "total" and abundance:
                raw_means.append(np.exp(values).mean(axis=0))
                raw_sds.append(np.exp(values).std(axis=0))
        out[trait] = (np.concatenate(means), np.concatenate(sds))
        if raw_means:
            out["abundance"] = (np.concatenate(raw_means), np.concatenate(raw_sds))
    return out
