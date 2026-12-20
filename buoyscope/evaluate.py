"""Run the layout and interpolation comparisons on identical historical fields."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import NOISE
from .data import Ocean
from .design import BUDGETS, Grid, condition, sphere, train_basis
from .kernel import GROUPS, columns, diagonal, load_params, local

SEED = 7401
REPEATS = 64


def observations(anomaly, candidates):
    """Quantize to millidegrees so the browser can replay the exact experiment."""
    rng = np.random.default_rng(SEED)
    target = np.rint(anomaly * 1000) / 1000
    noise = np.rint(rng.normal(0, NOISE, (len(target), len(candidates))) * 1000) / 1000
    return target, target[:, candidates] + noise


@dataclass
class Archive:
    y: np.ndarray
    truth: np.ndarray
    months: np.ndarray
    years: np.ndarray
    weights: np.ndarray

    def mse(self, pred):
        err = pred - self.truth
        return (err * err) @ self.weights


def archive(ocean, grid, fields, observed, split):
    keep = ocean.split(split)
    return Archive(
        observed[keep],
        fields[keep],
        ocean.months[keep],
        ocean.years[keep],
        grid.weights,
    )


def positions(grid, sites):
    ids = np.searchsorted(grid.candidates, sites)
    if np.any(ids >= len(grid.candidates)) or np.any(grid.candidates[ids] != sites):
        raise ValueError("layout is off lattice")
    return ids


def reconstruct(data, grid, prior, sites, variance=None):
    """Condition once per calendar month and reuse that map over years."""
    readings = positions(grid, sites)
    out = np.empty_like(data.truth)
    var = np.empty_like(out) if variance is not None else None
    for m in range(len(prior)):
        where = slice(None) if len(prior) == 1 else np.flatnonzero(data.months == m)
        ix = readings[m] if readings.ndim == 2 else readings
        gain, reduction = condition(prior[m][:, ix], grid.candidates[ix])
        out[where] = data.y[where][:, ix] @ gain.T
        if variance is not None:
            var[where] = variance[m] - reduction
    return out, var


def distance(grid):
    xyz = sphere(grid.xy)
    return np.sqrt(np.maximum(2 - 2 * xyz @ xyz[grid.candidates].T, 0.0)) * 180 / np.pi


def geographic(d, scale, std):
    r = np.sqrt(3) * d / scale
    return (std**2 * (1 + r) * np.exp(-r))[None]


def idw(data, d, idx, power):
    w = np.maximum(d[:, idx], 1e-4) ** (-power)
    return data.y[:, idx] @ (w / w.sum(1, keepdims=True)).T


def tune(data, grid, d, std):
    """Choose the two geographic baselines without observing test maps."""
    rng = np.random.default_rng(8901)
    masks = [rng.choice(len(grid.candidates), 16, replace=False) for _ in range(24)]
    powers = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0)
    lengths = (2.0, 4.0, 6.0, 8.0, 10.0, 14.0, 20.0, 28.0)
    power_scores = {}
    geo_scores = {}
    for p in powers:
        power_scores[p] = float(
            np.sqrt(np.mean([data.mse(idw(data, d, i, p)) for i in masks]))
        )
    for scale in lengths:
        k = geographic(d, scale, std)
        errors = [
            data.mse(reconstruct(data, grid, k, grid.candidates[i])[0]) for i in masks
        ]
        geo_scores[scale] = float(np.sqrt(np.mean(errors)))
    return {
        "power": min(power_scores, key=power_scores.get),
        "length": min(geo_scores, key=geo_scores.get),
        "validation_rmse": {"idw": power_scores, "geographic": geo_scores},
    }


def paired(treatment, control, years):
    """Resample entire years, preserving the pairing of methods and all weeks per year."""
    unique = np.unique(years)

    def groups(a):
        return np.array([a[years == year].sum() for year in unique])

    left, right = groups(treatment), groups(control)
    rng = np.random.default_rng(519)
    indices = rng.integers(len(unique), size=(5000, len(unique)))
    delta = 1 - np.sqrt(left[indices].sum(1) / right[indices].sum(1))
    return {
        "reduction": float(1 - np.sqrt(left.sum() / right.sum())),
        "interval": np.quantile(delta, [0.025, 0.975]).tolist(),
        "by_year": {
            str(y): float(v)
            for y, v in zip(unique, 1 - np.sqrt(left / right), strict=True)
        },
    }


def rmse(a):
    return float(np.sqrt(np.mean(a)))


def interval_report(calib, test, grid, prior, sites, var):
    """Assess marginal Gaussian intervals before and after one held-out scale correction."""
    val, cv = reconstruct(calib, grid, prior, sites, var)
    pred, v = reconstruct(test, grid, prior, sites, var)
    if min(v.min(), cv.min()) <= 0:
        raise ValueError("non-positive posterior variance")
    scale = np.sqrt(np.mean(((val - calib.truth) ** 2 / cv) @ grid.weights))

    def metrics(s):
        radius = 1.6448536269514722 * s * np.sqrt(v)
        coverage = (np.abs(pred - test.truth) <= radius) @ grid.weights
        return {
            "coverage": float(coverage.mean()),
            "mean_width": float(2 * (radius @ grid.weights).mean()),
            "by_year": {
                str(y): float(coverage[test.years == y].mean())
                for y in np.unique(test.years)
            },
        }

    return {
        "nominal": 0.90,
        "multiplier": float(scale),
        "raw": metrics(1.0),
        "rescaled": metrics(scale),
    }


def run():
    ocean = Ocean.load()
    grid = Grid.from_ocean(ocean)
    basis, x = train_basis(ocean)
    fields, readings = observations(x, grid.candidates)
    val, cal, test = [
        archive(ocean, grid, fields, readings, s)
        for s in ("validation", "calibration", "test")
    ]
    factors = basis.seasonal(load_params())
    corr = local(grid.xy, grid.candidates)
    prior = np.stack([columns(grid.xy, z, grid.candidates, corr) for z in factors])
    static = basis.factors(np.ones((len(grid.xy), GROUPS)))
    unit = columns(grid.xy, static, grid.candidates, corr)[None]
    b = basis.modes
    eof = b @ b[grid.candidates].T
    eof[grid.candidates, np.arange(len(grid.candidates))] += (
        basis.residual[grid.candidates] ** 2
    )
    d = distance(grid)
    std = float(np.sqrt((x[ocean.split("train")] ** 2).mean()))
    hp = tune(val, grid, d, std)
    geo = geographic(d, hp["length"], std)
    print("Geographic baselines", hp["power"], hp["length"], flush=True)
    with np.load("build/layouts.npz") as f:
        layouts = dict(f)
    clim = test.mse(0.0)
    report = {
        "weeks": len(test.years),
        "candidates": len(grid.candidates),
        "targets": len(grid.targets),
        "random_layouts": REPEATS,
        "noise_std_celsius": NOISE,
        "noise_seed": SEED,
        "baselines": hp,
        "climatology_rmse": rmse(clim),
        "budgets": {},
        "intervals_16": interval_report(
            cal, test, grid, prior, layouts["integrated"][:16], diagonal(factors)
        ),
    }
    layouts_rng = np.random.default_rng(816)
    random_ids = np.stack(
        [layouts_rng.permutation(len(grid.candidates)) for _ in range(REPEATS)]
    )
    fixed = {
        "integrated": layouts["integrated"],
        "monthly": layouts["monthly"],
        "uncertainty": layouts["uncertainty"],
        "farthest": layouts["farthest"],
    }
    interpolation = {
        "eof": eof[None],
        "geographic": geo,
        "ungated": unit,
        "learned": prior,
    }
    for n in BUDGETS:
        print("Evaluating", n, flush=True)
        layouts_at_n = {name: layout[..., :n] for name, layout in fixed.items()}
        layouts_at_n["even"] = layouts["even_" + str(n)]
        policy = {
            k: test.mse(reconstruct(test, grid, prior, v)[0])
            for k, v in layouts_at_n.items()
        }
        errors = {m: [] for m in [*interpolation, "idw"]}
        for ix in random_ids[:, :n]:
            for key, k in interpolation.items():
                estimate, _ = reconstruct(test, grid, k, grid.candidates[ix])
                errors[key].append(test.mse(estimate))
            errors["idw"].append(test.mse(idw(test, d, ix, hp["power"])))
        means = {m: np.mean(v, axis=0) for m, v in errors.items()}
        policy["random"] = means["learned"]
        random_rmses = np.sqrt(np.mean(errors["learned"], axis=1))
        sample = {
            "layout_rmse": {k: rmse(v) for k, v in policy.items()},
            "interpolation_rmse": {k: rmse(v) for k, v in means.items()},
            "random_rmse_quantiles": np.quantile(
                random_rmses, [0, 0.1, 0.5, 0.9, 1]
            ).tolist(),
            "integrated_vs": {
                k: paired(policy["integrated"], v, test.years)
                for k, v in policy.items()
                if k != "integrated"
            },
            "learned_vs": {
                k: paired(means["learned"], v, test.years)
                for k, v in means.items()
                if k != "learned"
            },
        }
        if n == 16:
            sample["by_year"] = {
                str(y): {k: rmse(v[test.years == y]) for k, v in policy.items()}
                for y in np.unique(test.years)
            }
        print(sample["layout_rmse"], sample["interpolation_rmse"], flush=True)
        report["budgets"][str(n)] = sample
    Path("results/benchmark.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    run()
