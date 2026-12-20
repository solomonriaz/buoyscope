"""A positive semidefinite Pacific covariance from empirical modes and local kernels."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import BANDS, RANGES, RANK

# Variance fractions for three local kernels and the unresolved fine structure.
RESIDUAL = np.sqrt([0.45, 0.32, 0.15, 0.08])
GROUPS = len(BANDS) + len(RESIDUAL)
SCALE = 1.3


def local(xy, sites):
    """Anisotropic Matérn-3/2 kernels on a continuous Pacific longitude axis."""
    delta = xy[:, None, :] - xy[sites][None, :, :]
    out = []
    for east, north in RANGES:
        r = np.sqrt(3 * ((delta[:, :, 0] / east) ** 2 + (delta[:, :, 1] / north) ** 2))
        out.append((1 + r) * np.exp(-r))
    return out


def principal_modes(anomaly, rank=RANK):
    """Truncated empirical covariance factor from the smaller temporal Gram matrix."""
    from scipy.linalg import eigh

    h = np.asarray(anomaly, dtype=np.float64)
    if rank >= min(h.shape):
        raise ValueError("rank must be smaller than both data dimensions")
    n = len(h)
    _, vectors = eigh(h @ h.T, subset_by_index=[n - rank, n - 1], driver="evr")
    b = h.T @ vectors[:, ::-1] / np.sqrt(n)
    signs = np.sign(b[np.argmax(abs(b), axis=0), np.arange(rank)])
    return b * signs


@dataclass
class Basis:
    xy: np.ndarray
    modes: np.ndarray
    residual: np.ndarray
    features: np.ndarray

    @classmethod
    def fit(cls, xy, anomaly, climatology):
        b = principal_modes(anomaly)
        variance = (anomaly**2).mean(0)
        remaining = np.sqrt(np.maximum(variance - (b * b).sum(1), 1e-8))
        frac = np.column_stack(
            [
                np.sqrt((b[:, i:j] ** 2).sum(1) / np.maximum(variance, 1e-8))
                for i, j in BANDS
            ]
        )
        x, y = xy.T
        features = np.column_stack(
            [
                (x - 200) / 85,
                y / 35,
                np.abs(y) / 35,
                np.log(np.maximum(variance, 1e-8)) * 0.5,
                (climatology[0] - 25) / 6,
                np.hypot(climatology[1], climatology[5]) / 4,
                frac * 2,
                remaining / np.sqrt(np.maximum(variance, 1e-8)),
            ]
        )
        return cls(xy, b, remaining, features)

    def design(self, month):
        theta = month * 2 * np.pi / 12
        season = np.array(
            [np.sin(theta), np.cos(theta), np.sin(2 * theta), np.cos(2 * theta)]
        )
        return np.column_stack(
            [self.features, np.broadcast_to(season, (len(self.xy), 4))]
        )

    def factors(self, gates):
        """Compile the per-location gates to a compact inference representation."""
        if gates.shape != (len(self.xy), GROUPS):
            raise ValueError("one scale per location and covariance group required")
        b = self.modes.copy()
        for g, (i, j) in enumerate(BANDS):
            b[:, i:j] *= gates[:, g, None]
        a = self.residual[:, None] * RESIDUAL * gates[:, len(BANDS) :]
        return np.column_stack((b, a))

    def seasonal(self, params):
        return np.stack(
            [
                self.factors(apply_gates(self.design(month), params))
                for month in range(12)
            ]
        )


def load_params(path=Path("build/gates.npz")):
    with np.load(path) as archive:
        return {key: np.asarray(v, float) for key, v in archive.items()}


def apply_gates(design, params):
    """NumPy equivalent of the trained PyTorch gating network."""
    x = design
    for i in [0, 2, 4]:
        x = x @ params[f"{i}.weight"].T + params[f"{i}.bias"]
        if i != 4:
            x = x / (1 + np.exp(-x))
    return np.exp(SCALE * np.tanh(x))


def columns(xy, factors, sites, correlations=None):
    """Columns of the latent covariance, before observation noise."""
    sites = np.asarray(sites, dtype=int)
    if sites.ndim != 1 or np.any((sites < 0) | (sites >= len(xy))):
        raise ValueError("invalid cell index")
    b = factors[:, :RANK]
    k = b @ b[sites].T
    if correlations is None:
        correlations = local(xy, sites)
    for j, c in enumerate(correlations):
        s = factors[:, RANK + j]
        k += s[:, None] * s[sites] * c
    k[sites, np.arange(len(sites))] += factors[sites, -1] ** 2
    return k


def diagonal(factors):
    return np.einsum("...d,...d->...", factors, factors)
