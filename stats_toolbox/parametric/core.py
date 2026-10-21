import numpy as np

from stats_toolbox.core import Distribution
from stats_toolbox.typing import BroadcastableFloat, Shape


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

    def __init__(self, **kwargs):
        params_dict = {key: value for key, value in kwargs.items()}
        self.params = Parameters(params_dict)

    @property
    def shape(self) -> Shape:
        return self.params.shape
