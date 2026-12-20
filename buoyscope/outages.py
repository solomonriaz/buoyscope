"""Efficient one-exchange sensor design for a persistent single-station outage."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import NOISE
from .data import Ocean
from .design import Grid, train_basis
from .evaluate import archive, observations, positions, reconstruct, rmse
from .kernel import columns, load_params, local


@dataclass
class Exchange:
    """Monthly Gram matrices for the two design objectives. Indices are lattice-local."""

    a: np.ndarray
    g: np.ndarray

    @classmethod
    def build(cls, priors, grid):
        a = priors[:, grid.candidates, :].copy()
        a += NOISE**2 * np.eye(len(grid.candidates))
        g = np.stack([k.T @ (grid.weights[:, None] * k) for k in priors])
        return cls(a, g)

    def evaluate(self, ids):
        """Annual mean reduction, and reduction lost if each station alone goes offline."""
        p = np.linalg.inv(self.a[:, ids, :][:, :, ids])
        gram = self.g[:, ids, :][:, :, ids]
        explained = np.trace(p @ gram, axis1=1, axis2=2)
        losses = np.diagonal(p @ gram @ p, axis1=1, axis2=2) / np.diagonal(
            p, axis1=1, axis2=2
        )
        return float(explained.mean()), losses.mean(0)

    def additions(self, ids):
        """Evaluate every possible extension of ids in a single block inverse update."""
        a_rows = self.a[:, ids, :]
        g_rows = self.g[:, ids, :]
        g = g_rows[:, :, ids]
        p = np.linalg.inv(a_rows[:, :, ids])
        before = np.trace(p @ g, axis1=1, axis2=2)
        # D maps each candidate covariance onto the current station set.
        d = p @ a_rows
        q = np.diagonal(self.a, axis1=1, axis2=2) - np.sum(d * a_rows, axis=1)
        # Existing positions are never eligible. Their Schur complements are zero.
        q[:, ids] = 1.0
        resid = g_rows - g @ d
        norm = np.diagonal(self.g, axis1=1, axis2=2) - np.sum(
            d * (g_rows + resid), axis=1
        )
        marginal = norm / q
        scale = d / q[:, None, :]
        impact = np.diagonal(p @ g @ p, axis1=1, axis2=2)[:, :, None]
        norm_after = impact - 2 * scale * (p @ resid) + scale**2 * norm[:, None, :]
        precision_after = np.diagonal(p, axis1=1, axis2=2)[:, :, None] + d * scale
        # A single site stays offline across every month, so maximize after averaging.
        loss = np.maximum(
            (norm_after / precision_after).mean(0).max(0), marginal.mean(0)
        )
        plain = before.mean() + marginal.mean(0)
        plain[ids] = -np.inf
        return plain, plain - loss

    def optimize(self, start, robust=False, limit=32):
        ids = np.array(start, copy=True)
        nominal, loss = self.evaluate(ids)
        current = nominal - loss.max() if robust else nominal
        history = [float(current)]
        for _ in range(limit):
            best = current
            pair = None
            for i in range(len(ids)):
                candidates = self.additions(np.delete(ids, i))[int(robust)]
                j = int(candidates.argmax())
                if candidates[j] > best:
                    best = candidates[j]
                    pair = (i, j)
            if best - current <= 1e-8:
                break
            ids[pair[0]] = pair[1]
            history.append(float(best))
            current = best
        return ids, history


def main():
    ocean = Ocean.load()
    grid = Grid.from_ocean(ocean)
    basis, x = train_basis(ocean)
    factors = basis.seasonal(load_params())
    corr = local(grid.xy, grid.candidates)
    priors = np.stack([columns(grid.xy, z, grid.candidates, corr) for z in factors])
    calc = Exchange.build(priors, grid)
    with np.load("build/layouts.npz") as base:
        layouts = {"integrated": base["integrated"][:16], "even": base["even_16"]}
    report = {"budget": 16, "search": {}, "layouts": {}}
    start = positions(grid, layouts["integrated"])
    for name in ("refined", "resilient"):
        ids, history = calc.optimize(start, robust=name == "resilient")
        layouts[name] = grid.candidates[ids]
        report["search"][name] = history
        print(name, len(history) - 1, "exchanges", history[-1], flush=True)
    np.savez("build/alternatives.npz", **layouts)

    # Evaluate only after both networks have been chosen.
    fields, readings = observations(x, grid.candidates)
    test = archive(ocean, grid, fields, readings, "test")
    for name, sites in layouts.items():
        forecast, impact = calc.evaluate(positions(grid, sites))
        errors = []
        for i in range(len(sites)):
            excluded = np.delete(sites, i)
            pred, _ = reconstruct(test, grid, priors, excluded)
            errors.append(rmse(test.mse(pred)))
        intact = rmse(test.mse(reconstruct(test, grid, priors, sites)[0]))
        report["layouts"][name] = {
            "sites": grid.xy[sites].tolist(),
            "expected_variance_reduction": forecast,
            "expected_loss_if_offline": impact.tolist(),
            "intact_rmse": intact,
            "rmse_if_offline": errors,
            "worst_rmse": max(errors),
            "worst_location": grid.xy[sites[np.argmax(errors)]].tolist(),
        }
        print(name, "intact", intact, "worst", max(errors))
    Path("results/outages.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
