"""Repeat the main comparison with four additional fits, leaving seed 19 untouched."""

import json
from pathlib import Path

import numpy as np

from buoyscope.data import Ocean
from buoyscope.design import Grid, greedy, train_basis
from buoyscope.evaluate import REPEATS, archive, observations, reconstruct, rmse
from buoyscope.kernel import columns, load_params, local
from buoyscope.train import fit


def main():
    sea = Ocean.load()
    grid = Grid.from_ocean(sea)
    basis, anomaly = train_basis(sea)
    corr = local(grid.xy, grid.candidates)
    truth, readings = observations(anomaly, grid.candidates)
    test = archive(sea, grid, truth, readings, "test")
    rng = np.random.default_rng(816)
    random_layouts = [rng.permutation(grid.candidates)[:16] for _ in range(REPEATS)]
    reference = json.loads(Path("results/benchmark.json").read_text())["budgets"]["16"]
    original = np.load("build/layouts.npz")["integrated"][:16]
    rows = []
    for seed in (19, 23, 29, 31, 37):
        if seed == 19:
            stats = Path("results/training.json")
            params = load_params()
        else:
            folder = Path("build/replicates") / str(seed)
            stats = folder / "training.json"
            history_file = folder / "gates.npz"
            fit(seed=seed, output=history_file, history=stats)
            params = load_params(history_file)
        log = json.loads(stats.read_text())
        selected = min(log["history"], key=lambda row: row["val_nll_without_constant"])
        prior = np.stack(
            [columns(grid.xy, f, grid.candidates, corr) for f in basis.seasonal(params)]
        )
        sites, _ = greedy(prior, grid, 16)
        loss = rmse(test.mse(reconstruct(test, grid, prior, sites)[0]))
        random = rmse(
            [
                test.mse(reconstruct(test, grid, prior, layout)[0])
                for layout in random_layouts
            ]
        )
        if seed == 19:
            np.testing.assert_array_equal(sites, original)
            np.testing.assert_allclose(random, reference["layout_rmse"]["random"])
            np.testing.assert_allclose(loss, reference["layout_rmse"]["integrated"])
        row = {
            "seed": seed,
            "step": selected["step"],
            "layout_rmse": loss,
            "random_rmse": random,
            "placement_reduction": 1 - loss / random,
            "reduction_vs_ungated": 1
            - random / reference["interpolation_rmse"]["ungated"],
            "shared_sites": len(set(original) & set(sites)),
            "sites": grid.xy[sites].tolist(),
        }
        print(
            "Result",
            seed,
            "layout",
            loss,
            "random",
            random,
            "shared",
            row["shared_sites"],
            flush=True,
        )
        rows.append(row)
    Path("results/seeds.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
