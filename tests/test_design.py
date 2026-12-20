"""Independent dense conditioning checks for search, swaps and outage calculations."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from buoyscope import NOISE
from buoyscope.design import (
    Grid,
    condition,
    even,
    farthest,
    greedy,
    scores,
    update_inplace,
)
from buoyscope.outages import Exchange


@pytest.fixture
def case():
    rng = np.random.default_rng(521)
    cells = 31
    xy = rng.uniform([120, -30], [280, 30], size=(cells, 2))
    candidates = np.arange(0, cells, 3)
    w = rng.uniform(size=cells)
    w[candidates] = 0
    grid = Grid(xy, candidates, w / w.sum())
    u = rng.normal(size=(3, cells, 9))
    cov = u @ u.transpose(0, 2, 1) + np.eye(cells) * 0.7
    return grid, cov


def dense(k, grid, ids):
    ix = grid.candidates[list(ids)]
    cross = k[:, ix]
    return k - cross @ np.linalg.solve(
        k[np.ix_(ix, ix)] + np.eye(len(ix)) * NOISE**2, cross.T
    )


def reduction(grid, prior, ids):
    return np.mean(
        [(np.diag(k) - np.diag(dense(k, grid, ids))) @ grid.weights for k in prior]
    )


def test_cholesky_matches_dense_inverse(case):
    grid, ks = case
    sites = grid.candidates[[0, 1, 4]]
    for k in ks:
        g, v = condition(k[:, sites], sites)
        assert_allclose(g @ k[sites], k - dense(k, grid, [0, 1, 4]), atol=1e-11)
        assert_allclose(v, np.diag(k - dense(k, grid, [0, 1, 4])), atol=1e-11)
        assert np.all(v >= 0)
    with pytest.raises(ValueError, match="distinct"):
        condition(ks[0][:, sites], [0, 0, 2])


@pytest.mark.parametrize("rule", ["integrated", "uncertainty"])
def test_greedy_picks_best_remaining_site_at_each_step(case, rule):
    grid, ks = case
    chosen, gains = greedy(ks[:, :, grid.candidates], grid, count=6, rule=rule)
    selected = []
    for site, gain in zip(chosen, gains, strict=True):

        def utility(j):
            if rule == "integrated":
                return reduction(grid, ks, [*selected, j]) - reduction(
                    grid, ks, selected
                )
            return np.mean(
                [np.diag(dense(k, grid, selected))[grid.candidates[j]] for k in ks]
            )

        remaining = set(range(len(grid.candidates))) - set(selected)
        expected = max(remaining, key=utility)
        assert grid.candidates[expected] == site
        assert_allclose(utility(expected), gain, atol=1e-11)
        selected.append(expected)


def test_rank_one_updates_match_conditioning_all_at_once(case):
    grid, ks = case
    for k in ks:
        cols = k[:, grid.candidates].copy()
        for site in [7, 2, 5]:
            update_inplace(cols, grid, site)
        assert_allclose(cols, dense(k, grid, [7, 2, 5])[:, grid.candidates], atol=1e-11)
        assert (scores(cols, grid) >= 0).all()


def test_outage_losses_are_independent_refits(case):
    grid, ks = case
    ex = Exchange.build(ks[:, :, grid.candidates], grid)
    ids = np.array([2, 7, 5, 3, 8])
    nominal, losses = ex.evaluate(ids)
    expected = reduction(grid, ks, ids)
    assert_allclose(nominal, expected)
    for i, loss in enumerate(losses):
        assert_allclose(loss, expected - reduction(grid, ks, np.delete(ids, i)))


def test_fast_swap_formula_against_every_outage_and_candidate(case):
    grid, ks = case
    ex = Exchange.build(ks[:, :, grid.candidates], grid)
    ids = np.array([1, 3, 5, 7])
    ordinary, robust = ex.additions(ids)
    for j in range(len(grid.candidates)):
        if j in ids:
            assert np.isneginf(robust[j]) and np.isneginf(ordinary[j])
            continue
        proposed = np.append(ids, j)
        assert_allclose(ordinary[j], reduction(grid, ks, proposed))
        direct = [
            reduction(grid, ks, np.delete(proposed, i)) for i in range(len(proposed))
        ]
        assert_allclose(robust[j], min(direct))


@pytest.mark.parametrize("robust", [True, False])
def test_exchange_search_is_monotone_and_locally_optimal(case, robust):
    grid, ks = case
    ex = Exchange.build(ks[:, :, grid.candidates], grid)
    ids, history = ex.optimize([1, 2, 4, 6], robust=robust)
    assert (np.diff(history) > 0).all()
    for i in range(len(ids)):
        options = ex.additions(np.delete(ids, i))[int(robust)]
        assert options.max() <= history[-1] + 1e-8


@pytest.mark.parametrize("method", [even, farthest])
def test_coverage_sites_are_valid(case, method):
    grid, _ = case
    ids = method(grid, 7)
    assert len(set(ids)) == 7
    assert set(ids) <= set(grid.candidates)
