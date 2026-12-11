"""Copulas: joint distributions on [0, 1]^d with uniform margins.

A copula has a `shape` (a batch of independent copulas) and a dimension `dim`. The axis of the dimension is always
the axis 0, on the left, and the batch is aligned on the right: points have shape (dim, *rest) and samples
(dim, n, *shape).
"""

from stats_toolbox.copula.archimedean import ClaytonCopula
from stats_toolbox.copula.core import Copula
from stats_toolbox.copula.empirical import pseudo_observations
from stats_toolbox.copula.gaussian import GaussianCopula
from stats_toolbox.copula.independence import IndependenceCopula
from stats_toolbox.copula.joint import JointDistribution

__all__: list[str] = [
    "ClaytonCopula",
    "Copula",
    "GaussianCopula",
    "IndependenceCopula",
    "JointDistribution",
    "pseudo_observations",
]
