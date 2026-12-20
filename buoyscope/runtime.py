"""Small inference API over the same public model and readings as the browser."""

import hashlib
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np

from . import NOISE, RANK
from .design import Grid, condition, scores
from .kernel import Basis, apply_gates, columns, diagonal

PACKAGED = Path(__file__).resolve().parent / "_data"
DEFAULT = PACKAGED if PACKAGED.is_dir() else PACKAGED.parent.parent / "docs"


@dataclass
class Estimate:
    mean: np.ndarray
    sd: np.ndarray


@dataclass
class Snapshot:
    week: str
    sites: np.ndarray
    readings: np.ndarray
    estimate: Estimate
    reference: np.ndarray
    rmse: float
    baseline: float


class Lab:
    """Fit-free replay and custom conditioning using zero-based candidate IDs."""

    def __init__(self, root=DEFAULT):
        root = Path(root)
        meta = json.loads((root / "model.json").read_text())
        if meta["version"] != 1 or meta["rank"] != RANK or meta["noise"] != NOISE:
            raise ValueError("incompatible archive")

        def array(name, dtype):
            raw = (root / name).read_bytes()
            if hashlib.sha256(raw).hexdigest() != meta["hash"][name]:
                raise ValueError("bad archive checksum for " + name)
            return np.frombuffer(raw, dtype=dtype)

        self.weeks = meta["dates"]
        self.layouts = meta["layouts"]
        self.index = np.array(meta["index"])
        r, c = np.unravel_index(self.index, meta["grid"])
        xy = np.column_stack([116 + 2 * c, 34 - 2 * r]).astype(float)
        can = np.array(meta["candidates"])
        w = np.cos(np.deg2rad(xy[:, 1]))
        w[can] = 0
        self.grid = Grid(xy, can, w / w.sum())
        self.coordinates = xy[can].copy()
        n = len(self.index)
        values = array("basis.bin", "<f4").reshape(n, -1).astype(float)
        self.basis = Basis(xy, values[:, :RANK], values[:, RANK], values[:, RANK + 1 :])
        self.params = {key: np.array(v) for key, v in meta["gates"].items()}
        self.archive = array("archive.bin", "<i2").reshape(
            len(self.weeks), n + len(can)
        )
        self.cache = {}

    def factors(self, month):
        """Public callers use calendar months 1–12."""
        if not isinstance(month, (int, np.integer)) or not 1 <= month <= 12:
            raise ValueError("month must be a calendar month from 1 to 12")
        if month not in self.cache:
            gates = apply_gates(self.basis.design(month - 1), self.params)
            self.cache[month] = self.basis.factors(gates)
        return self.cache[month]

    def _check(self, sites):
        ids = np.asarray(sites)
        if (
            ids.ndim != 1
            or (ids.size and ids.dtype.kind not in "iu")
            or (ids < 0).any()
            or (ids >= len(self.coordinates)).any()
        ):
            raise ValueError("invalid candidate IDs")
        if len(np.unique(ids)) != len(ids):
            raise ValueError("each station must be distinct")
        return ids.astype(int)

    def preset(self, name="integrated", budget=16, month=1):
        if not isinstance(budget, (int, np.integer)) or not 0 <= budget <= 48:
            raise ValueError("budget must be between 0 and 48")
        if name == "even":
            name = f"even_{budget}"
        if name not in self.layouts:
            raise ValueError("unknown design or unavailable budget")
        values = self.layouts[name]
        if name == "monthly":
            self.factors(month)
            values = values[month - 1]
        if (
            budget > len(values)
            or (name.startswith("even_") or name in ("refined", "resilient"))
            and budget != len(values)
        ):
            raise ValueError("this layout has a fixed size")
        return np.array(values[:budget], int)

    def predict(self, month, sites, readings):
        """Estimate anomaly in °C and marginal posterior SD for each valid ocean cell."""
        ids = self._check(sites)
        readings = np.asarray(readings, dtype=float)
        if readings.shape != ids.shape or not np.isfinite(readings).all():
            raise ValueError("one finite anomaly is required per station")
        cells = self.grid.candidates[ids]
        f = self.factors(month)
        k = columns(self.grid.xy, f, cells)
        gain, reduction = condition(k, cells)
        return Estimate(
            gain @ readings, np.sqrt(np.maximum(diagonal(f) - reduction, 0))
        )

    def suggest(self, month, sites):
        """Return the next candidate ID and predicted reduction in area-weighted °C²."""
        ids = self._check(sites)
        if len(ids) == len(self.coordinates):
            raise ValueError("no candidates remain")
        g = self.grid
        k = columns(g.xy, self.factors(month), g.candidates)
        gain, _ = condition(k[:, ids], g.candidates[ids])
        conditioned = k - gain @ k[g.candidates[ids]]
        benefit = scores(conditioned, g)
        benefit[ids] = -np.inf
        best = int(benefit.argmax())
        return best, float(benefit[best])

    def replay(self, week="2022-06-26", sites=None):
        """Take only the selected simulated readings, then score against the NOAA field."""
        if week not in self.weeks:
            raise ValueError(
                f"expected a weekly start from {self.weeks[0]} to {self.weeks[-1]} (Sundays)"
            )
        row = self.archive[self.weeks.index(week)]
        n = len(self.index)
        ids = self.preset() if sites is None else self._check(sites)
        measurements = row[n + ids].astype(float) / 1000
        estimate = self.predict(date.fromisoformat(week).month, ids, measurements)
        reference = row[:n].astype(float) / 1000
        rmse = float(np.sqrt(self.grid.weights @ (estimate.mean - reference) ** 2))
        base = float(np.sqrt(self.grid.weights @ reference**2))
        return Snapshot(week, ids, measurements, estimate, reference, rmse, base)
