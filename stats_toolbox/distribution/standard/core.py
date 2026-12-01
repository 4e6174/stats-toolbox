from abc import abstractmethod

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
    @abstractmethod
    def _mean(self) -> float:
        """Mean."""

    @property
    @abstractmethod
    def _var(self) -> float:
        """Variance."""
