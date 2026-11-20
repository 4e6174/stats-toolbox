from abc import abstractmethod

import numpy as np
from numpy.typing import NDArray

from stats_toolbox.distribution.core import Distribution
from stats_toolbox.errors import ShapeError
from stats_toolbox.numpy_engine.checks import broadcast_with_shape
from stats_toolbox.typing import BroadcastableFloat, Shape


def _broadcast_params_shape(params: dict[str, NDArray]) -> Shape:
    return broadcast_with_shape(
        [param.shape for param in params.values()], list(params)
    )


class Parameters:
    """Parameters of a distribution, converted to float64 and broadcast together.

    The shape is fixed at construction: values can change, the shape cannot.
    """

    _params: dict[str, NDArray[np.float64]]
    _shape: Shape

    def __init__(self, params_dict: dict[str, BroadcastableFloat]):
        self._params = {
            name: np.asarray(value, dtype=np.float64)
            for name, value in params_dict.items()
        }
        self._shape = _broadcast_params_shape(self._params)

    @property
    def shape(self) -> Shape:
        return self._shape

    def get(self, name: str) -> NDArray[np.float64]:
        return self._params.get(name)

    def set(self, name: str, value: BroadcastableFloat):
        params = {**self._params, name: np.asarray(value, dtype=np.float64)}
        shape = _broadcast_params_shape(params)
        if shape != self._shape:
            raise ShapeError(
                f"Cannot change the shape of the parameters from {self._shape} to {shape}: build a new distribution instead"
            )
        self._params = params


class ParametricDistribution(Distribution):
    """
    Distribution defined by parameters, whose shape is the broadcast shape of the parameters.
    """

    params: Parameters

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
