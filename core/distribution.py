import numpy as np
from scipy.special import erfinv

from core import labels
from core.base import ParametricDistribution
from core.schemas import Parameters
from core.typing import BroadcastableFloat, Density, Probability, Value


class Exponential(ParametricDistribution):
    def __init__(self, mean: BroadcastableFloat):

        self.params = Parameters({labels.MEAN: mean})

    @property
    def mean(self) -> BroadcastableFloat:
        return self.params.get(labels.MEAN)

    def pdf(self, x: Value) -> Density:
        return (1 / self.mean) * np.exp(-x / self.mean)

    def cdf(self, x: Value) -> Density:
        return 1 - np.exp(-x / self.mean)

    def icdf(self, x: Probability) -> Value:
        return -np.log(1 - x) * self.mean


class Normal(ParametricDistribution):
    def __init__(self, mean: BroadcastableFloat, std: BroadcastableFloat):
        self.params = Parameters({labels.MEAN: mean, labels.STD: std})

    @property
    def mean(self) -> BroadcastableFloat:
        return self.params.get(labels.MEAN)

    @property
    def std(self) -> BroadcastableFloat:
        return self.params.get(labels.STD)

    def pdf(self, x: Value) -> Density:
        return (1 / (np.sqrt(2 * np.pi) * self.std)) * np.exp(
            -((x - self.mean) ** 2) / (2 * self.std**2)
        )

    def cdf(self, x: Value) -> Density:
        return (1 / 2) * (1 + erfinv((x - self.mean) / (np.sqrt(2) * np.std)))

    def icdf(self, x: Probability) -> Value:
        return self.mean + self.std * np.sqrt(2) * erfinv(2 * x - 1)
