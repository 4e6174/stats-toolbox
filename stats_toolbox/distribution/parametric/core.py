from abc import abstractmethod
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from stats_toolbox.distribution.core import Distribution
from stats_toolbox.distribution.utils import (
    check_finite,
    check_positive,
    read_only_array,
)
from stats_toolbox.numpy_engine.checks import broadcast_with_shape
from stats_toolbox.typing import BroadcastableFloat, Shape


def _broadcast_params_shape(params: dict[str, NDArray]) -> Shape:
    return broadcast_with_shape(
        [param.shape for param in params.values()], list(params)
    )


class Parameters:
    """Parameters of a distribution, converted to float64 and broadcast together.

    All the parameters must be finite, and those listed in positive strictly positive.
    Immutable: the values are stored as read-only copies.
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
        return self._shape

    def get(self, name: str) -> NDArray[np.float64]:
        return self._params[name]


class ParametricDistribution(Distribution):
    """
    Distribution defined by parameters, whose shape is the broadcast shape of the parameters.
    """

    _params: Parameters  # Set by the constructor of each subclass

    @property
    def params(self) -> Parameters:
        return self._params

    @property
    def shape(self) -> Shape:
        return self.params.shape

    @property
    def mean(self) -> BroadcastableFloat:
        """Mean of each element. Shape self.shape, read-only: copy before modifying"""
        return np.broadcast_to(self._mean, self.shape)[()]

    @property
    def var(self) -> BroadcastableFloat:
        """Variance of each element. Shape self.shape, read-only: copy before modifying"""
        return np.broadcast_to(self._var, self.shape)[()]

    @property
    @abstractmethod
    def _mean(self) -> BroadcastableFloat:
        """Mean, broadcastable to self.shape"""

    @property
    @abstractmethod
    def _var(self) -> BroadcastableFloat:
        """Variance, broadcastable to self.shape"""
