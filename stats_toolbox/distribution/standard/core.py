from abc import abstractmethod

import numpy as np

from stats_toolbox.distribution.core import Distribution
from stats_toolbox.typing import Shape


class StandardDistribution(Distribution):
    """Distribution without parameter, of shape (): a single fixed law.

    Use AffineTransformationDistribution to move or rescale it, and the other tools of the toolbox to batch it.

    Subclasses implement `_mean` and `_var`, as scalars.
    """

    @property
    def shape(self) -> Shape:
        return ()

    @property
    def mean(self) -> float:
        return np.float64(self._mean)

    @property
    def var(self) -> float:
        return np.float64(self._var)

    @property
    @abstractmethod
    def _mean(self) -> float:
        """Mean."""

    @property
    @abstractmethod
    def _var(self) -> float:
        """Variance."""
