"""Learn seasonal, spatial covariance scales by predicting masked ocean cells."""

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import BANDS, NOISE
from .data import Ocean
from .kernel import GROUPS, RESIDUAL, SCALE, Basis, local


def network(width):
    return nn.Sequential(
        nn.Linear(width, 32),
        nn.SiLU(),
        nn.Linear(32, 32),
        nn.SiLU(),
        nn.Linear(32, GROUPS),
    )


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float32)


@dataclass
class Fold:
    """Each withheld time block uses a climatology and covariance fitted outside it."""

    basis: Basis
    fields: np.ndarray
    months: np.ndarray
    design: np.ndarray

    @classmethod
    def build(cls, ocean, reference, withheld):
        if np.any(reference & withheld):
            raise ValueError("covariance fit includes training targets")
        x, c = ocean.anomalies(reference)
        basis = Basis.fit(ocean.xy, x[reference], c)
        design = np.stack([basis.design(i) for i in range(12)]).astype("f")
        return cls(basis, x[withheld], ocean.months[withheld], design)

    def sample(self, rng, n=16, queries=192, batch=16):
        """Draw a shared station layout and multiple weeks with independent noise."""
        ix = rng.choice(len(self.basis.xy), n + queries, replace=False)
        weeks = rng.integers(len(self.fields), size=batch)
        readings = self.fields[np.ix_(weeks, ix)]
        readings[:, :n] += rng.normal(0, NOISE, (batch, n))
        x = self.design[self.months[weeks, None], ix]
        cross, diag = components(self.basis, ix, n)
        return tuple(map(tensor, (x, readings, cross, diag)))


def components(basis, ix, n):
    """Ungated covariance columns for the observed and queried points."""
    b = basis.modes[ix]
    u = basis.residual[ix, None] * RESIDUAL
    c = []
    d = []
    for start, end in BANDS:
        block = b[:, start:end]
        c.append(block @ block[:n].T)
        d.append((block * block).sum(1))
    for j, k in enumerate(local(basis.xy[ix], np.arange(n))):
        c.append(k * u[:, j, None] * u[:n, j])
        d.append(u[:, j] ** 2)
    c.append(np.eye(len(ix), n) * u[:n, -1] ** 2)
    d.append(u[:, -1] ** 2)
    return np.stack(c, -1), np.column_stack(d)


def condition(gates, values, cross, diag):
    """Differentiable posterior on a mini-batch without forming the full map covariance."""
    n = cross.shape[1]
    k = torch.einsum("bpg,psg,bsg->bps", gates, cross, gates[:, :n])
    prior = (gates[:, n:].square() * diag[n:]).sum(-1)
    chol = torch.linalg.cholesky(k[:, :n] + NOISE**2 * torch.eye(n, device=k.device))
    whitened = torch.linalg.solve_triangular(
        chol, k[:, n:].transpose(1, 2), upper=False
    )
    y = torch.linalg.solve_triangular(chol, values[:, :n, None], upper=False)
    pred = (whitened.transpose(1, 2) @ y).squeeze(-1)
    var = (prior - whitened.square().sum(1)).clamp_min(1e-6)
    return pred, var


def loss(model, inputs):
    x, values, cross, diag = inputs
    scales = SCALE * torch.tanh(model(x))
    pred, var = condition(scales.exp(), values, cross, diag)
    errors = (pred - values[:, cross.shape[1] :]).square()
    nll = 0.5 * (torch.log(var) + errors / var).mean()
    return nll + 0.002 * scales.square().mean(), nll.detach(), errors.mean().detach()


def training_folds(ocean):
    train = ocean.split("train")
    for start in range(1982, 2010, 7):
        target = train & (ocean.years >= start) & (ocean.years < start + 7)
        dates = ocean.dates[target]
        reference = train & (
            (ocean.dates < dates.min() - np.timedelta64(28, "D"))
            | (ocean.dates > dates.max() + np.timedelta64(28, "D"))
        )
        yield Fold.build(ocean, reference, target)


def fit(
    steps=3000,
    seed=19,
    output=Path("build/gates.npz"),
    history=Path("results/training.json"),
):
    output.parent.mkdir(parents=True, exist_ok=True)
    history.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    ocean = Ocean.load()
    cv = list(training_folds(ocean))
    valid = Fold.build(ocean, ocean.split("train"), ocean.split("validation"))
    print("Time folds", [len(f.months) for f in cv], "validation", len(valid.months))
    model = network(valid.design.shape[2])
    print(sum(p.numel() for p in model.parameters()), "parameters")
    # Unit gates start the optimizer at the empirical plus local kernel.
    nn.init.zeros_(model[-1].bias)
    nn.init.zeros_(model[-1].weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, steps, eta_min=0.00015
    )
    budgets = (4, 8, 16, 24, 32, 48)
    check_rng = np.random.default_rng(604)
    checks = [valid.sample(check_rng, n) for _ in range(12) for n in budgets]
    rng = np.random.default_rng(seed)
    log = []
    best = float("inf")
    t0 = time.time()
    for step in range(steps + 1):
        if step % 100 == 0 or step == steps:
            with torch.no_grad():
                metrics = np.array(
                    [
                        (a.item(), b.item())
                        for _, a, b in (loss(model, s) for s in checks)
                    ]
                )
                val_nll, val_mse = metrics.mean(0)
            log.append(
                {
                    "step": step,
                    "val_nll_without_constant": float(val_nll),
                    "val_rmse": float(np.sqrt(val_mse)),
                }
            )
            print(
                f"{step:04d} NLL* {val_nll:.5f} RMSE {np.sqrt(val_mse):.5f}  {time.time() - t0:.1f}s",
                flush=True,
            )
            if val_nll < best:
                best = val_nll
                np.savez(
                    output,
                    **{k: v.numpy().copy() for k, v in model.state_dict().items()},
                )
            history.write_text(
                json.dumps({"seed": seed, "steps": steps, "history": log}, indent=2)
                + "\n"
            )
        if step == steps:
            break
        fold = cv[rng.integers(len(cv))]
        batch = fold.sample(rng, int(rng.choice(budgets)))
        objective, _, _ = loss(model, batch)
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--steps", type=int, default=3000)
    cli.add_argument("--seed", type=int, default=19)
    args = cli.parse_args()
    fit(args.steps, args.seed)
