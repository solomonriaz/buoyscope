"""BuoyScope: reconstruct weekly sea surface temperature anomalies from sparse sensors."""

NOISE = 0.10
RANK = 32
BANDS = ((0, 1), (1, 4), (4, 12), (12, RANK))
# Equatorial scale in degrees east-west and north-south, respectively.
RANGES = ((3.0, 2.5), (11.0, 4.5), (19.0, 13.0))
SPLITS = {
    "train": (1982, 2009),
    "validation": (2010, 2012),
    "calibration": (2013, 2014),
    "test": (2015, 2022),
}
