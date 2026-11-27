from abc import abstractmethod
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from stats_toolbox._numpy_engine.checks import broadcast_with_shape
from stats_toolbox.distribution.core import Distribution
from stats_toolbox.distribution.utils import (
    check_finite,
    check_positive,
    read_only_array,
)
from stats_toolbox.typing import BroadcastableFloat, Shape


def _broadcast_params_shape(params: dict[str, NDArray]) -> Shape:
    """Broadcast shape of the parameters, with an error naming them if incompatible."""
    return broadcast_with_shape(
        [param.shape for param in params.values()], list(params)
    )


class Parameters:
    """Named parameters of a distribution, broadcast together and stored as read-only float64 arrays.

    Args:
        params_dict (dict[str, BroadcastableFloat]): Values of the parameters, by name. All must be finite.
        positive (Sequence[str]): Names of the parameters that must be strictly positive.
    """

    _params: dict[str, NDArray[np.float64]]
    _shape: Shape

    def __init__(
        self,
        params_dict: dict[str, BroadcastableFloat],
        positive: Sequence[str] = (),
    ):
        self._params = {}
        for name, value in params_dict.items():
            value = read_only_array(value)
            if name in positive:
                check_positive(name, value)
            else:
                check_finite(name, value)
            self._params[name] = value
        self._shape = _broadcast_params_shape(self._params)

    @property
    def shape(self) -> Shape:
        """Broadcast shape of the parameters."""
        return self._shape

    def get(self, name: str) -> NDArray[np.float64]:
        """Value of a parameter."""
        return self._params[name]


class ParametricDistribution(Distribution):
    """Distribution defined by parameters.

    Broadcastable, following the shape of the parameters.

    Subclasses set `_params` in their constructor and implement `_mean` and `_var`.
    """

    _params: Parameters  # Set by the constructor of each subclass

    @property
    def params(self) -> Parameters:
        """Parameters of the distribution."""
        self._check_ready()
        return self._params

    @property
    def shape(self) -> Shape:
        return self.params.shape

    @property
    def mean(self) -> BroadcastableFloat:
        # Read-only view: copy before modifying
        return np.broadcast_to(self._mean, self.shape)[()]

    @property
    def var(self) -> BroadcastableFloat:
        # Read-only view: copy before modifying
        return np.broadcast_to(self._var, self.shape)[()]

    @property
    @abstractmethod
    def _mean(self) -> BroadcastableFloat:
        """Mean, broadcastable to `shape`."""

    @property
    @abstractmethod
    def _var(self) -> BroadcastableFloat:
        """Variance, broadcastable to `shape`."""
