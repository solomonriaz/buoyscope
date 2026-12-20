"""Condition a Gaussian field and plan sparse sensor layouts without looking at readings."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import NOISE
from .data import GRID, Ocean
from .kernel import Basis, columns, load_params, local

BUDGETS = (4, 8, 16, 32, 48)
MAX_SITES = max(BUDGETS)


@dataclass
class Grid:
    xy: np.ndarray
    candidates: np.ndarray
    weights: np.ndarray

    @classmethod
    def from_ocean(cls, ocean):
        r, c = np.unravel_index(ocean.index, GRID)
        can = np.flatnonzero((r % 2 == 1) & (c % 2 == 0))
        w = ocean.weights.copy()
        w[can] = 0.0
        return cls(ocean.xy, can, w / w.sum())

    @property
    def targets(self):
        return np.flatnonzero(self.weights > 0)


def condition(k, sites, noise=NOISE):
    """Linear posterior map and reduction in marginal variance.

    k consists of N rows and one column per observed cell, in the order of sites.
    """
    from scipy.linalg import solve_triangular

    sites = np.asarray(sites, int)
    if k.shape[1] != len(sites) or len(np.unique(sites)) != len(sites):
        raise ValueError("expected one covariance column per distinct site")
    if not len(sites):
        return k.copy(), np.zeros(len(k))
    chol = np.linalg.cholesky(k[sites] + noise**2 * np.eye(len(sites)))
    white = solve_triangular(chol, k.T, lower=True, check_finite=False)
    gain = solve_triangular(chol.T, white, lower=False, check_finite=False).T
    return gain, np.sum(white**2, axis=0)


def scores(cov, grid, rule="integrated"):
    """One-step expected variance reduction for all candidates."""
    var = cov[grid.candidates, np.arange(len(grid.candidates))]
    if rule == "uncertainty":
        return var
    if rule != "integrated":
        raise ValueError("unknown design criterion")
    return np.einsum("i,ij,ij->j", grid.weights, cov, cov) / (var + NOISE**2)


def update_inplace(cov, grid, j):
    """Rank-one Schur complement, keeping only columns for possible stations."""
    col = cov[:, j].copy()
    actual = grid.candidates[j]
    cov -= np.outer(col / (col[actual] + NOISE**2), col[grid.candidates])


def greedy(priors, grid, count=MAX_SITES, rule="integrated"):
    """Use one layout for all supplied months. Average marginal benefits over months."""
    if count > len(grid.candidates) or count < 0 or not len(priors):
        raise ValueError("invalid sensor budget or empty prior list")
    matrices = np.array(priors, copy=True, order="C")
    chosen = []
    gains = []
    for _ in range(count):
        benefit = np.mean([scores(c, grid, rule) for c in matrices], axis=0)
        benefit[chosen] = -np.inf
        j = int(benefit.argmax())
        chosen.append(j)
        gains.append(benefit[j])
        for c in matrices:
            update_inplace(c, grid, j)
    return grid.candidates[chosen], np.array(gains)


def sphere(xy):
    lon, lat = np.deg2rad(xy).T
    return np.column_stack(
        (np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat))
    )


def farthest(grid, count=MAX_SITES):
    """Greedy geographic coverage, starting near the area-weighted center."""
    all_xyz = sphere(grid.xy)
    xyz = all_xyz[grid.candidates]
    j = int((xyz @ (grid.weights @ all_xyz)).argmax())
    nearest = np.full(len(xyz), np.inf)
    result = []
    for _ in range(count):
        result.append(j)
        nearest = np.minimum(nearest, np.sum((xyz - xyz[j]) ** 2, axis=1))
        j = int(nearest.argmax())
    return grid.candidates[result]


def even(grid, count):
    """Area-weighted Lloyd iterations on the sphere, snapped to the candidate grid."""
    all_xyz = sphere(grid.xy)
    xyz = all_xyz[grid.candidates]
    sites = farthest(grid, count)
    for _ in range(40):
        nearest = np.argmax(all_xyz @ all_xyz[sites].T, axis=1)
        picked = []
        for i, current in enumerate(sites):
            member = nearest == i
            center = grid.weights[member] @ all_xyz[member]
            similarity = xyz @ (center if np.any(center) else all_xyz[current])
            similarity[picked] = -np.inf
            picked.append(int(similarity.argmax()))
        new = grid.candidates[picked]
        if np.array_equal(new, sites):
            break
        sites = new
    return sites


def train_basis(ocean):
    train = ocean.split("train")
    x, c = ocean.anomalies(train)
    return Basis.fit(ocean.xy, x[train], c), x


def compute(grid, factors):
    corr = local(grid.xy, grid.candidates)
    prior = np.stack([columns(grid.xy, f, grid.candidates, corr) for f in factors])
    layouts = {}
    for rule in ("integrated", "uncertainty"):
        layout, gains = greedy(prior, grid, rule=rule)
        layouts[rule] = layout
        layouts[f"{rule}_gains"] = gains
        print(rule, grid.xy[layout[:4]].tolist(), flush=True)
    layouts["monthly"] = np.stack([greedy([k], grid)[0] for k in prior])
    layouts["farthest"] = farthest(grid)
    for n in BUDGETS:
        layouts["even_" + str(n)] = even(grid, n)
    return layouts


def main():
    ocean = Ocean.load()
    grid = Grid.from_ocean(ocean)
    basis, _ = train_basis(ocean)
    factors = basis.seasonal(load_params())
    layouts = compute(grid, factors)
    Path("build").mkdir(exist_ok=True)
    np.savez("build/layouts.npz", **layouts)
    print("Candidate sites", len(grid.candidates), "scored cells", len(grid.targets))


if __name__ == "__main__":
    main()
