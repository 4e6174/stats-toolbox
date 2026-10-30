from functools import wraps

import numpy as np

from stats_toolbox.core import Distribution
from stats_toolbox.typing import BroadcastableFloat, Shape, Value


class Parameters:
    _params: dict[str, BroadcastableFloat]

    @property
    def shape(self):
        return np.broadcast_shapes(
            *(np.asarray(param).shape for param in self._params.values())
        )

    def __init__(self, params_dict: dict[str, BroadcastableFloat]):
        self._params = params_dict

    def get(self, name: str) -> BroadcastableFloat:
        return self._params.get(name)

    def set(self, name: str, value: BroadcastableFloat):
        self._params[name] = value


class ParametricDistribution(Distribution):
    params: Parameters

    @property
    def shape(self) -> Shape:
        return self.params.shape


def zero_on_negative(method):
    @wraps(method)
    def wrapper(self: ParametricDistribution, x: Value):
        x = np.asarray(x, dtype=np.float64)
        x = np.broadcast_to(x, np.broadcast_shapes(x.shape, self.shape))
        return np.where(x < 0, 0.0, method(self, np.maximum(x, 0)))[()]

    return wrapper


def non_negative_support(cls):
    for name in ("pdf", "cdf"):
        if name not in cls.__dict__:
            raise TypeError(f"{cls.__name__} must define {name} itself")
        setattr(cls, name, zero_on_negative(cls.__dict__[name]))
    return cls
