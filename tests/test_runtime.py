import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from buoyscope.kernel import columns, diagonal
from buoyscope.runtime import DEFAULT, Lab

lab = Lab()


def test_replay_inventory_and_scoring_mask():
    assert len(lab.weeks) == 417
    assert len(lab.coordinates) == 640
    assert len(lab.index) == 2611
    assert len(lab.grid.targets) == 1971
    assert_array_equal(
        np.diff(np.array(lab.weeks, dtype="datetime64[D]")).astype(int), 7
    )
    assert_allclose(lab.grid.weights.sum(), 1.0)
    assert not lab.grid.weights[lab.grid.candidates].any()
    assert not set(lab.grid.candidates) & set(lab.grid.targets)


def test_checksum_mismatch_rejected(tmp_path):
    (tmp_path / "model.json").write_bytes((DEFAULT / "model.json").read_bytes())
    (tmp_path / "basis.bin").write_bytes(b"not a valid basis")
    with pytest.raises(ValueError, match="checksum"):
        Lab(tmp_path)


def test_kernel_is_symmetric_positive_definite():
    ix = np.arange(0, len(lab.index), 37)
    for m in (1, 4, 7, 10):
        f = lab.factors(m)
        k = columns(lab.grid.xy, f, ix)[ix]
        assert_allclose(k, k.T, atol=1e-12)
        assert_allclose(np.diag(k), diagonal(f)[ix])
        np.linalg.cholesky(k)


def test_order_invariant_and_empty_network():
    ids = lab.preset()
    first, reverse = lab.replay(sites=ids), lab.replay(sites=ids[::-1])
    assert_allclose(first.estimate.mean, reverse.estimate.mean, atol=1e-12)
    assert_allclose(first.estimate.sd, reverse.estimate.sd, atol=1e-12)
    cleared = lab.replay(sites=[])
    assert_allclose(cleared.estimate.mean, 0.0)
    assert cleared.rmse == cleared.baseline
    assert np.all(first.estimate.sd <= cleared.estimate.sd + 1e-10)


def test_hidden_reference_and_unused_readings_cannot_affect_prediction():
    untouched = Lab()
    a = untouched.replay()
    values = untouched.archive.copy()
    row = values[untouched.weeks.index(a.week)]
    mask = np.ones(len(row), dtype=bool)
    mask[len(untouched.index) + a.sites] = False
    row[mask] = 2700
    untouched.archive = values
    b = untouched.replay()
    assert a.rmse != b.rmse
    assert_array_equal(a.estimate.mean, b.estimate.mean)
    assert_array_equal(a.estimate.sd, b.estimate.sd)


def test_best_site_reduces_expected_variance_by_reported_amount():
    a = lab.replay()
    j, benefit = lab.suggest(6, a.sites)
    b = lab.replay(sites=np.append(a.sites, j))
    assert j not in a.sites
    assert_allclose(
        (a.estimate.sd**2 - b.estimate.sd**2) @ lab.grid.weights, benefit, atol=1e-12
    )
    assert benefit > 0


@pytest.mark.parametrize("ids", [[0, 0], [-1], [640], [2.5], [[1, 2]], ["0"]])
def test_invalid_stations_are_rejected(ids):
    with pytest.raises(ValueError):
        lab.replay(sites=ids)


@pytest.mark.parametrize(
    "name,budget", [("integrated", 49), ("even", 3), ("refined", 8), ("missing", 16)]
)
def test_invalid_presets_are_rejected(name, budget):
    with pytest.raises(ValueError):
        lab.preset(name, budget)


def test_invalid_date_and_readings():
    with pytest.raises(ValueError, match="weekly"):
        lab.replay("2015-01-05")
    with pytest.raises(ValueError, match="month"):
        lab.predict(0, [], [])
    with pytest.raises(ValueError, match="finite"):
        lab.predict(5, [1, 2], [0.23, np.nan])
    with pytest.raises(ValueError, match="finite"):
        lab.predict(5, [1, 2], [0.23])


def test_command_line():
    output = subprocess.check_output(
        [sys.executable, "-m", "buoyscope", "--week", "2015-11-01", "--json"]
    )
    result = json.loads(output)
    assert result["week"] == "2015-11-01"
    assert len(result["sites"]) == 16
    assert_allclose(result["rmse"], lab.replay(result["week"]).rmse)


@pytest.mark.skipif(not shutil.which("node"), reason="Node needed for browser parity")
def test_numpy_and_browser_agree():
    result = json.loads(subprocess.check_output(["node", "tests/parity.mjs"]))
    for example in result:
        frame = lab.replay(example["week"], example["sites"])
        assert_allclose(frame.estimate.mean, example["estimate"], rtol=0, atol=1e-9)
        assert_allclose(frame.estimate.sd, example["sd"], rtol=0, atol=1e-9)
        assert_allclose(frame.reference, example["reference"], rtol=0, atol=1e-9)
        assert_allclose(frame.rmse, example["rmse"], rtol=0, atol=1e-9)
        if example["suggestion"]:
            month = int(example["week"][5:7])
            j, gain = lab.suggest(month, frame.sites)
            assert j == example["suggestion"]["site"]
            assert_allclose(gain, example["suggestion"]["gain"], atol=1e-11)


def test_benchmark_matches_shipped_model_on_all_weeks():
    reference = json.loads(Path("results/benchmark.json").read_text())["budgets"]["16"]
    mse = np.mean([lab.replay(w).rmse ** 2 for w in lab.weeks])
    assert_allclose(np.sqrt(mse), reference["layout_rmse"]["integrated"], atol=1e-7)
