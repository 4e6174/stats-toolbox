from abc import ABC, abstractmethod

import numpy as np

from core.schemas import Parameters
from core.typing import BroadcastableFloat, Density, Probability, Shape, Value


class Distribution(ABC):
    @property
    @abstractmethod
    def shape(self) -> Shape: ...

    @property
    @abstractmethod
    def mean(self) -> BroadcastableFloat: ...

    @property
    @abstractmethod
    def var(self) -> BroadcastableFloat: ...

    @abstractmethod
    def pdf(x: Value) -> Density: ...

    @abstractmethod
    def cdf(x: Value) -> Probability: ...

    @abstractmethod
    def icdf(x: Probability) -> Value: ...

    def sample(self, n: int) -> Value:
        size = (n, *self.shape)
        u = np.random.uniform(size=size)
        value = self.icdf(u)
        return value


class ParametricDistribution(Distribution):
    params: Parameters

    def __init__(self, **kwargs):
        params_dict = {key: value for key, value in kwargs.items()}
        self.params = Parameters(params_dict)

    @property
    def shape(self) -> Shape:
        return self.params.shape
