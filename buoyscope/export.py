"""Ship the learned kernel and all held-out virtual observations for local inference."""

import hashlib
import json
from pathlib import Path

import numpy as np

from . import BANDS, NOISE, RANGES, RANK
from .data import GRID, Ocean
from .design import Grid, train_basis
from .evaluate import observations, positions
from .kernel import RESIDUAL, SCALE, load_params


def checksum(payload):
    return hashlib.sha256(payload).hexdigest()


def export(destination=Path("docs")):
    destination.mkdir(parents=True, exist_ok=True)
    ocean = Ocean.load()
    grid = Grid.from_ocean(ocean)
    basis, anomaly = train_basis(ocean)
    test = ocean.split("test")
    truth, readings = observations(anomaly, grid.candidates)
    packed = np.column_stack((truth[test], readings[test]))
    if np.max(abs(packed)) > 32:
        raise ValueError("archive exceeds millidegree format")
    archive = np.rint(1000 * packed).astype("<i2").tobytes()
    raw = (
        np.column_stack((basis.modes, basis.residual, basis.features))
        .astype("<f4")
        .tobytes()
    )
    with (
        np.load("build/layouts.npz") as base,
        np.load("build/alternatives.npz") as extra,
    ):
        presets = {
            k: positions(grid, v).tolist()
            for k, v in {**extra, **base}.items()
            if k
            in (
                "integrated",
                "refined",
                "resilient",
                "farthest",
                "uncertainty",
                "monthly",
            )
            or k.startswith("even_")
        }
    params = load_params()
    model = {
        "version": 1,
        "grid": list(GRID),
        "index": ocean.index.tolist(),
        "candidates": grid.candidates.tolist(),
        "dates": ocean.dates[test].astype(str).tolist(),
        "noise": NOISE,
        "rank": RANK,
        "groups": BANDS,
        "ranges": RANGES,
        "residual": RESIDUAL.tolist(),
        "limit": SCALE,
        "inputs": basis.features.shape[1],
        "gates": {k: v.tolist() for k, v in params.items()},
        "layouts": presets,
        "hash": {"basis.bin": checksum(raw), "archive.bin": checksum(archive)},
    }
    (destination / "basis.bin").write_bytes(raw)
    (destination / "archive.bin").write_bytes(archive)
    (destination / "model.json").write_text(
        json.dumps(model, separators=(",", ":")) + "\n"
    )
    print(len(raw), "basis bytes,", len(archive), "archive bytes")


def publish_metrics():
    full = json.loads(Path("results/benchmark.json").read_text())
    outages = json.loads(Path("results/outages.json").read_text())
    overview = {
        "climatology": full["climatology_rmse"],
        "layouts": {k: v["layout_rmse"] for k, v in full["budgets"].items()},
        "interpolation": {
            k: v["interpolation_rmse"] for k, v in full["budgets"].items()
        },
        "outages": {
            k: [v["intact_rmse"], v["worst_rmse"]]
            for k, v in outages["layouts"].items()
        },
    }
    Path("docs/summary.json").write_text(json.dumps(overview, indent=2) + "\n")


if __name__ == "__main__":
    export()
    publish_metrics()
