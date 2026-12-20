"""Verify the NOAA files and prepare a gridded weekly Pacific archive."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from . import SPLITS

BASE = "https://downloads.psl.noaa.gov/Datasets/noaa.oisst.v2/"
SOURCES = {
    "lsmask.nc": "7f5a9e7459a42c29ec5658e1458f71205034de1a01fc30f8225d5905a8fe2078",
    "sst.wkmean.1981-1989.nc": "09fab28b43270399d2919f01cc49cc681a4f7d24e4959a80d6eac1dbc788eb2b",
    "sst.wkmean.1990-present.nc": "07cb78dcda836d1322897141fbdd79be1bd20190eeb10ffe6e9596588d2160f8",
}
RAW = Path("build/raw")
GRID = (35, 85)


def ensure(url, path, digest):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        temp = path.with_suffix(".part")
        with urlopen(url, timeout=120) as src, temp.open("wb") as dst:
            while block := src.read(2**20):
                dst.write(block)
        with temp.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"source hash mismatch for {url}")
        temp.replace(path)
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"source hash mismatch for {path}")


def harmonic(dates):
    """Calendar basis evaluated at the midpoint of each seven-day average."""
    days = dates.astype("datetime64[D]") + np.timedelta64(3, "D")
    start = days.astype("datetime64[Y]")
    years = (start + np.timedelta64(1, "Y")).astype("datetime64[D]") - start.astype(
        "datetime64[D]"
    )
    phase = (days - start.astype("datetime64[D]")) / years
    x = 2 * np.pi * phase[:, None] * np.arange(1, 5)
    return np.column_stack([np.ones(len(x)), np.cos(x), np.sin(x)])


@dataclass
class Ocean:
    dates: np.ndarray
    sst: np.ndarray
    index: np.ndarray
    xy: np.ndarray

    @classmethod
    def load(cls, root=Path("build/ocean.npz")):
        with np.load(root) as data:
            return cls(**data)

    @property
    def years(self):
        return self.dates.astype("datetime64[Y]").astype(int) + 1970

    @property
    def months(self):
        return self.dates.astype("datetime64[M]").astype(int) % 12

    @property
    def weights(self):
        a = np.cos(np.deg2rad(self.xy[:, 1]))
        return a / a.sum()

    def split(self, name):
        lo, hi = SPLITS[name]
        return (self.years >= lo) & (self.years <= hi)

    def anomalies(self, training):
        if not np.any(training):
            raise ValueError("empty training split")
        design = harmonic(self.dates)
        coef = np.linalg.lstsq(design[training], self.sst[training], rcond=None)[0]
        return self.sst - design @ coef, coef


def aggregate(sst, mask):
    """Average only 2 × 2 blocks with four valid ocean pixels."""
    rows, cols = GRID
    if mask.shape != (2 * rows, 2 * cols) or sst.shape[1:] != mask.shape:
        raise ValueError("unexpected regional shape")
    valid = mask.reshape(rows, 2, cols, 2).all(axis=(1, 3))
    ids = np.flatnonzero(valid)
    x = sst.reshape(len(sst), rows, 2, cols, 2).mean(axis=(2, 4), dtype=np.float64)
    return x.reshape(len(sst), -1)[:, ids], ids


def prepare():
    import netCDF4

    for source, key in SOURCES.items():
        ensure(BASE + source, RAW / source, key)
    with netCDF4.Dataset(RAW / "lsmask.nc") as f:
        mask = f["mask"][0, 55:125, 115:285].filled(0) == 1
    times = []
    blocks = []
    for source in list(SOURCES)[1:]:
        with netCDF4.Dataset(RAW / source) as f:
            np.testing.assert_equal(f["lat"][55:125].data, np.arange(34.5, -35.0, -1))
            np.testing.assert_equal(f["lon"][115:285].data, np.arange(115.5, 285.0, 1))
            days = netCDF4.num2date(f["time"][:], f["time"].units)
            dates = np.array(
                [d.strftime("%Y-%m-%d") for d in days], dtype="datetime64[D]"
            )
            # The newer series starts three days after the last weekly start in the older file.
            use = (
                (dates >= np.datetime64("1982-01-01"))
                & (dates < np.datetime64("2023-01-01"))
                & (dates != np.datetime64("1989-12-28"))
            )
            for idx in np.array_split(np.flatnonzero(use), 8):
                chunk = f["sst"][
                    int(idx[0]) : int(idx[-1]) + 1, 55:125, 115:285
                ].filled(np.nan)
                assert len(chunk) == len(idx)
                values, ids = aggregate(chunk, mask)
                times.append(dates[idx])
                blocks.append(values.astype(np.float32))
    dates = np.concatenate(times)
    data = np.vstack(blocks)
    assert np.isfinite(data).all() and data.min() > -3 and data.max() < 40
    assert np.all(np.diff(dates).astype(int) >= 7)
    row, col = np.unravel_index(ids, GRID)
    xy = np.column_stack([116 + col * 2, 34 - row * 2]).astype(float)
    ocean = Ocean(dates, data, ids, xy)
    np.savez("build/ocean.npz", **vars(ocean))
    report = {
        "source": BASE,
        "sha256": SOURCES,
        "shape": list(data.shape),
        "splits": {},
        "first": str(dates[0]),
        "last": str(dates[-1]),
        "date_hash": hashlib.sha256(dates.astype("<i8").tobytes()).hexdigest(),
        "omitted_overlap": "1989-12-28",
    }
    for split in SPLITS:
        d = dates[ocean.split(split)]
        report["splits"][split] = {"n": len(d), "first": str(d[0]), "last": str(d[-1])}
    text = json.dumps(report, indent=2)
    print(text)
    Path("results/data.json").write_text(text + "\n")


if __name__ == "__main__":
    prepare()
