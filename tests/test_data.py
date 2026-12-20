import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from buoyscope.data import GRID, Ocean, aggregate, harmonic
from buoyscope.evaluate import observations, paired
from buoyscope.kernel import principal_modes


def test_aggregation_drops_land_filled_coastal_cells():
    high = tuple(x * 2 for x in GRID)
    mask = np.ones(high, bool)
    mask[1, 1] = False
    values = np.arange(np.prod(high), dtype=float).reshape((1, *high))
    values[0, 1, 1] = 1e6
    low, ids = aggregate(values, mask)
    assert 0 not in ids and len(ids) == np.prod(GRID) - 1
    assert low.max() < 1e6
    assert_allclose(low[0, 0], values[0, :2, 2:4].mean())


def test_reference_cannot_see_future_anomalies():
    dates = np.arange("2008-01", "2016-01", dtype="datetime64[W]").astype(
        "datetime64[D]"
    )
    h = harmonic(dates)
    raw = h @ np.arange(h.shape[1] * 3).reshape(-1, 3)
    sea = Ocean(dates, raw, np.arange(3), np.zeros((3, 2)))
    train = sea.split("train")
    x, base = sea.anomalies(train)
    assert_allclose(x, 0.0, atol=1e-9)
    sea.sst[~train] += 50
    altered, c = sea.anomalies(train)
    assert_array_equal(c, base)
    assert_allclose(altered[~train], 50.0, atol=1e-9)


def test_harmonic_is_continuous_across_new_year():
    design = harmonic(
        np.array(["2019-12-28", "2019-12-29", "2020-02-26"], dtype="datetime64[D]")
    )
    assert design.shape == (3, 9)
    assert np.max(np.abs(design[1] - design[0])) < 0.08
    assert np.isfinite(design).all()


def test_modes_reproduce_svd_covariance():
    x = np.random.default_rng(118).normal(size=(63, 93))
    b = principal_modes(x, 7)
    _, s, v = np.linalg.svd(x, full_matrices=False)
    test = v[:7].T * (s[:7] / np.sqrt(len(x)))
    assert_allclose(b @ b.T, test @ test.T, atol=1e-10)
    with pytest.raises(ValueError):
        principal_modes(x, 70)


def test_noise_is_repeatable_and_does_not_move_truth():
    x = np.zeros((200, 100))
    t, y = observations(x, np.arange(0, 100, 2))
    assert_array_equal(t, x)
    assert_array_equal(y, observations(x, np.arange(0, 100, 2))[1])
    assert 0.095 < y.std() < 0.105


def test_paired_years_keep_a_constant_fraction():
    control = np.arange(1.0, 22.0)
    years = np.repeat([2018, 2019, 2020], [6, 8, 7])
    report = paired(control * 0.81, control, years)
    assert_allclose(report["reduction"], 0.1)
    assert_allclose(report["interval"], 0.1)
