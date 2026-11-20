"""Distributions built from existing ones, exactly: affine transformation, truncation, censoring and mixture."""

from stats_toolbox.transforms.affine import (
    AffineTransformationDistribution,
)
from stats_toolbox.transforms.bounds import (
    Bounds,
    CensoredDistribution,
    TruncatedDistribution,
)
from stats_toolbox.transforms.mixture import MixtureDistribution

__all__: list[str] = [
    "AffineTransformationDistribution",
    "Bounds",
    "CensoredDistribution",
    "MixtureDistribution",
    "TruncatedDistribution",
]
