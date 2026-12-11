r"""A small multi-task transformer: one token per input feature, one head per trait.

Every input feature j of a station becomes a token x_j w_j + b_j (feature tokenizer); a hidden (masked) feature
becomes m + b_j, with m a learned mask token, so that the model knows which feature is missing. A class token
is added, the tokens go through a few transformer blocks (azula.nn.dit.DiTBlock, no modulation), and the class
token feeds one small feed-forward head per trait (benthic/data/traits.py):
    - compositions: K logits, soft-label cross-entropy -sum_k p_k log softmax(z)_k,
    - indices: one logit, binary cross-entropy with the observed index as soft label,
    - total abundance: standardized log(total), squared error.

Training: every feature of every station is hidden with probability mask_p at every step (masked inputs), with
dropout and weight decay; full batch AdamW. A model is an ensemble of seeds: its prediction is the mean of the
expected targets of the members, and its SD their standard deviation.

Pre-training (optional): the tokenizer and the blocks first learn to reconstruct hidden features on the cells of
the run (no traits needed), with a linear decoder on every feature token; fit then starts from them (heads new,
smaller learning rate for the pre-trained part) and uses their scaler.

Importance: hiding a feature (or a group of features) at prediction time and measuring the loss of R^2 gives
its importance, the model having learned to predict with any subset of its inputs.
"""

import numpy as np
import torch
import torch.nn as nn

from azula.nn.dit import DiTBlock

# isort: split
from benthic.data.traits import KIND

# fmt: off
CONFIG = dict(
    width     = 32,    # channels of the tokens
    blocks    = 2,     # transformer blocks
    heads     = 4,     # attention heads
    dropout   = 0.1,   # dropout of the blocks and the heads
    mask_p    = 0.15,  # probability of hiding a feature during training
    epochs    = 400,   # full-batch steps
    lr        = 3e-3,  # learning rate of AdamW
    decay     = 1e-2,  # weight decay of AdamW
    members   = 5,     # seeds of the ensemble
    lr_init   = 0.3,   # factor of the learning rate of the pre-trained part (fit with init)
)

PRETRAIN = dict(
    mask_p    = 0.4,   # probability of hiding a feature
    epochs    = 40,    # passes over the cells
    batch     = 512,   # cells per step
    lr        = 2e-3,  # learning rate of AdamW
    decay     = 1e-2,  # weight decay of AdamW
    dropout   = 0.1,   # dropout of the blocks
)
# fmt: on

# Variables of the run whose features are log-transformed (positive and skewed)
LOG = ("par", "poc", "botfluxPOC", "botstress", "fCSED", "sCSED")


class Network(nn.Module):
    r"""Feature tokenizer, transformer blocks and one head per trait.

    Arguments:
        features: Number of input features.
        outputs:  {trait: number of outputs}.
    """

    def __init__(
        self, features: int, outputs: dict, width: int, blocks: int, heads: int, dropout: float
    ):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(features, width) / width**0.5)
        self.bias = nn.Parameter(torch.randn(features, width) / width**0.5)
        self.mask = nn.Parameter(torch.zeros(width))
        self.cls = nn.Parameter(torch.zeros(1, 1, width))
        self.blocks = nn.ModuleList([
            DiTBlock(width, ffn_factor=2, dropout=dropout, attention_heads=heads)
            for _ in range(blocks)
        ])
        self.norm = nn.LayerNorm(width)
        self.decoder = nn.Linear(
            width, 1
        )  # reconstruction of a feature from its token (pre-training)
        self.heads = nn.ModuleDict({
            trait: nn.Sequential(
                nn.Linear(width, width), nn.GELU(), nn.Dropout(dropout), nn.Linear(width, k)
            )
            for trait, k in outputs.items()
        })

    def encode(self, x: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        r"""Normalized tokens (n, 1 + d, width), class token first, from inputs x (n, d) and the hidden features (n, d)."""
        tokens = x[..., None] * self.weight + self.bias
        tokens = torch.where(hidden[..., None], self.mask + self.bias, tokens)
        h = torch.cat([self.cls.expand(len(x), 1, -1), tokens], dim=1)
        for block in self.blocks:
            h = block(h)
        return self.norm(h)

    def reconstruct(self, x: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        r"""Reconstructed features (n, d)."""
        return self.decoder(self.encode(x, hidden)[:, 1:]).squeeze(-1)

    def forward(self, x: torch.Tensor, hidden: torch.Tensor) -> dict:
        r"""Outputs of every head."""
        z = self.encode(x, hidden)[:, 0]
        return {trait: head(z) for trait, head in self.heads.items()}


class Scaler:
    r"""Log of the skewed positive features, then standardization, fitted on the training stations."""

    def __init__(self, X: np.ndarray, names: list):
        self.log = np.array([n.split("_")[0] in LOG for n in names])
        Z = self.transform_log(X)
        self.mean, self.std = Z.mean(axis=0), Z.std(axis=0) + 1e-8

    def transform_log(self, X: np.ndarray) -> np.ndarray:
        Z = X.astype(np.float64).copy()
        Z[:, self.log] = np.log10(np.clip(Z[:, self.log], 0, None) + 1e-6)
        return Z

    def __call__(self, X: np.ndarray) -> np.ndarray:
        return np.clip((self.transform_log(X) - self.mean) / self.std, -5, 5)


def loss(outputs: dict, T: dict) -> torch.Tensor:
    r"""Sum over the traits of their objective."""
    total = 0.0
    for trait, z in outputs.items():
        if KIND[trait] == "composition":
            total = total + -(T[trait] * torch.log_softmax(z, dim=1)).sum(dim=1).mean()
        elif KIND[trait] == "index":
            total = total + nn.functional.binary_cross_entropy_with_logits(z, T[trait])
        else:
            total = total + ((z - T[trait]) ** 2).mean()
    return total


def pretrain(X: np.ndarray, names: list, seed: int = 0, log=print, **config) -> dict:
    r"""Masked reconstruction of the features of the cells X (n, d): the tokenizer, blocks and scaler for fit(init=...).

    The loss is the squared error of the hidden features (standardized); 5 % of the cells are kept aside to
    report it at every epoch.
    """
    config = {**{k: CONFIG[k] for k in ("width", "blocks", "heads")}, **PRETRAIN, **config}
    scaler = Scaler(X, names)
    x = torch.as_tensor(scaler(X), dtype=torch.float32)
    torch.manual_seed(seed)
    order = torch.randperm(len(x))
    held, x = x[order[: len(x) // 20]], x[order[len(x) // 20 :]]
    net = Network(
        X.shape[1], {}, config["width"], config["blocks"], config["heads"], config["dropout"]
    )
    optimizer = torch.optim.AdamW(net.parameters(), lr=config["lr"], weight_decay=config["decay"])
    steps = config["epochs"] * -(-len(x) // config["batch"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)

    def masked_error(batch: torch.Tensor) -> torch.Tensor:
        hidden = torch.rand(batch.shape) < config["mask_p"]
        error = (net.reconstruct(batch, hidden) - batch) ** 2
        return (error * hidden).sum() / hidden.sum().clamp(min=1)

    history = []
    for epoch in range(config["epochs"]):
        net.train()
        for batch in x[torch.randperm(len(x))].split(config["batch"]):
            optimizer.zero_grad()
            masked_error(batch).backward()
            optimizer.step(), schedule.step()
        net.eval()
        with torch.no_grad():
            torch.manual_seed(10_000 + epoch)
            history.append(float(masked_error(held)))
        log(f"epoch {epoch + 1}: held-out masked error {history[-1]:.4f}")
    state = {k: v for k, v in net.state_dict().items() if not k.startswith("heads.")}
    return {"state": state, "scaler": scaler, "config": config, "history": history}


def fit(
    X: np.ndarray,
    T: dict,
    names: list,
    seed: int = 0,
    checkpoints: tuple = (),
    init: dict | None = None,
    **config,
) -> dict:
    r"""Ensemble of networks on inputs X (n, d) and targets {trait: (n, K)} (benthic/data/traits.py).

    Arguments:
        names:       Names of the input features (for the log transform).
        checkpoints: Epochs at which to also keep the weights (to select the number of epochs on validation).
        init:        A pre-trained model (pretrain): start from its tokenizer and blocks, and use its scaler.
        config:      Overrides of CONFIG.

    Returns:
        A fitted model: {"members": [state_dict per member, per epoch], ...} for predict.
    """
    config = {**CONFIG, **config}
    scaler = Scaler(X, names) if init is None else init["scaler"]
    total_mean, total_std = T["total_abundance"].mean(), T["total_abundance"].std() + 1e-8
    x = torch.as_tensor(scaler(X), dtype=torch.float32)
    t = {k: torch.as_tensor(v, dtype=torch.float32) for k, v in T.items()}
    t["total_abundance"] = (t["total_abundance"] - total_mean) / total_std
    outputs = {k: v.shape[1] for k, v in T.items()}
    epochs = sorted({*checkpoints, config["epochs"]})
    members = {e: [] for e in epochs}
    for m in range(config["members"]):
        torch.manual_seed(seed * 1000 + m)
        net = Network(
            X.shape[1],
            outputs,
            config["width"],
            config["blocks"],
            config["heads"],
            config["dropout"],
        )
        if init is None:
            groups = [{"params": net.parameters()}]
        else:
            net.load_state_dict(init["state"], strict=False)
            heads = [p for n, p in net.named_parameters() if n.startswith("heads.")]
            body = [p for n, p in net.named_parameters() if not n.startswith("heads.")]
            groups = [{"params": heads}, {"params": body, "lr": config["lr"] * config["lr_init"]}]
        optimizer = torch.optim.AdamW(groups, lr=config["lr"], weight_decay=config["decay"])
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs[-1])
        net.train()
        for epoch in range(1, epochs[-1] + 1):
            hidden = torch.rand(x.shape) < config["mask_p"]
            optimizer.zero_grad()
            loss(net(x, hidden), t).backward()
            optimizer.step(), schedule.step()
            if epoch in members:
                members[epoch].append({k: v.clone() for k, v in net.state_dict().items()})
    return {
        "members": members,
        "scaler": scaler,
        "outputs": outputs,
        "config": config,
        "total": (total_mean, total_std),
        "features": X.shape[1],
    }


@torch.no_grad()
def predict(
    fitted: dict, X: np.ndarray, hidden: np.ndarray | None = None, epoch: int | None = None
) -> dict:
    r"""Mean and SD over the members of the expected targets: {trait: (mean (n, K), sd (n, K))}.

    Arguments:
        hidden: (d,) or (n, d) boolean, the features to hide (None: none).
        epoch:  Checkpoint to use (default: the last epoch).
    """
    c = fitted["config"]
    epoch = epoch or max(fitted["members"])
    x = torch.as_tensor(fitted["scaler"](X), dtype=torch.float32)
    h = (
        torch.zeros(x.shape, dtype=torch.bool)
        if hidden is None
        else torch.as_tensor(np.broadcast_to(hidden, x.shape).copy())
    )
    net = Network(
        fitted["features"], fitted["outputs"], c["width"], c["blocks"], c["heads"], c["dropout"]
    )
    net.eval()
    samples = {trait: [] for trait in fitted["outputs"]}
    for state in fitted["members"][epoch]:
        net.load_state_dict(state)
        for trait, z in net(x, h).items():
            if KIND[trait] == "composition":
                samples[trait].append(torch.softmax(z, dim=1))
            elif KIND[trait] == "index":
                samples[trait].append(torch.sigmoid(z))
            else:
                samples[trait].append(z * fitted["total"][1] + fitted["total"][0])
    return {
        trait: (
            torch.stack(s).mean(0).numpy(),
            torch.stack(s).std(0).numpy() if len(s) > 1 else np.zeros_like(s[0].numpy()),
        )
        for trait, s in samples.items()
    }
