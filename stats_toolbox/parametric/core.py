from abc import abstractmethod
from functools import wraps

import numpy as np
from numpy.typing import NDArray

from stats_toolbox.core import Distribution
from stats_toolbox.typing import BroadcastableFloat, Density, Probability, Shape, Value


def _broadcast_params_shape(params: dict[str, NDArray]) -> Shape:
    return np.broadcast_shapes(*(param.shape for param in params.values()))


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
            raise ValueError(
                f"Cannot change the shape of the parameters from {self._shape} to {shape}: build a new distribution instead"
            )
        self._params = params


class ParametricDistribution(Distribution):
    """Distribution defined by parameters, whose shape is the broadcast shape of the parameters.

    Subclasses define _mean and _var from the parameters, with any shape broadcastable to the distribution shape.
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


def support(lower: float = -np.inf, upper: float = np.inf):
    """
    Class decorator: restrict _pdf and _cdf to the closed interval [lower, upper].
    Outside the support, the pdf is 0, and the cdf is 0 below lower and 1 from upper on (so cdf(upper) = 1).
    """
    if not lower < upper:
        raise ValueError(f"The support needs lower < upper, got [{lower}, {upper}]")

    def restrict_pdf(method):
        @wraps(method)
        def wrapper(self: ParametricDistribution, x: Value) -> Density:
            # x is already broadcast to the output shape by Distribution._evaluate
            inside = method(self, np.clip(x, lower, upper))
            return np.where((x < lower) | (x > upper), 0.0, inside)

        return wrapper

    def restrict_cdf(method):
        @wraps(method)
        def wrapper(self: ParametricDistribution, x: Value) -> Probability:
            inside = method(self, np.clip(x, lower, upper))
            return np.where(x < lower, 0.0, np.where(x >= upper, 1.0, inside))

        return wrapper

    def decorate(cls):
        for name, restrict in (("_pdf", restrict_pdf), ("_cdf", restrict_cdf)):
            # An inherited method may already be restricted
            if name not in cls.__dict__:
                raise TypeError(f"{cls.__name__} must define {name} itself")
            setattr(cls, name, restrict(cls.__dict__[name]))
        return cls

    return decorate
