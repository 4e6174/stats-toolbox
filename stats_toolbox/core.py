from abc import ABC, abstractmethod

import numpy as np

from stats_toolbox.typing import BroadcastableFloat, Density, Probability, Shape, Value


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
    def pdf(self, x: Value) -> Density: ...

    @abstractmethod
    def cdf(self, x: Value) -> Probability: ...

    @abstractmethod
    def icdf(self, x: Probability) -> Value: ...

    def sample(self, n: int) -> Value:
        size = (n, *self.shape)
        u = np.random.uniform(size=size)
        value = self.icdf(u)
        return value
