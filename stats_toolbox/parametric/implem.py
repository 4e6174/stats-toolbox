import numpy as np
from scipy.special import erf, erfinv

from stats_toolbox import labels
from stats_toolbox.parametric.core import (
    Parameters,
    ParametricDistribution,
    non_negative_support,
)
from stats_toolbox.typing import (
    BroadcastableFloat,
    CharacteristicValue,
    Density,
    Frequency,
    Probability,
    Value,
)


@non_negative_support
class Exponential(ParametricDistribution):
    def __init__(self, mean: BroadcastableFloat):

        self.params = Parameters({labels.MEAN: mean})

    @property
    def mean(self) -> BroadcastableFloat:
        return self.params.get(labels.MEAN)

    @property
    def var(self):
        return self.params.get(labels.MEAN) ** 2

    def pdf(self, x: Value) -> Density:
        return (1 / self.mean) * np.exp(-x / self.mean)

    def cdf(self, x: Value) -> Probability:
        return 1 - np.exp(-x / self.mean)

    def icdf(self, x: Probability) -> Value:
        return -np.log(1 - x) * self.mean

    def cf(self, t: Frequency) -> CharacteristicValue:
        return (1 / (1 - 1j * self.mean * t))[()]


class Normal(ParametricDistribution):
    def __init__(self, mean: BroadcastableFloat, std: BroadcastableFloat):
        self.params = Parameters({labels.MEAN: mean, labels.STD: std})

    @property
    def mean(self) -> BroadcastableFloat:
        return self.params.get(labels.MEAN)

    @property
    def var(self) -> BroadcastableFloat:
        return self.params.get(labels.STD) ** 2

    def pdf(self, x: Value) -> Density:
        return (1 / np.sqrt(2 * np.pi * self.var)) * np.exp(
            -((x - self.mean) ** 2) / (2 * self.var)
        )

    def cdf(self, x: Value) -> Probability:
        return (1 / 2) * (1 + erf((x - self.mean) / (np.sqrt(2 * self.var))))

    def icdf(self, x: Probability) -> Value:
        return self.mean + np.sqrt(2 * self.var) * erfinv(2 * x - 1)

    def cf(self, t: Frequency) -> CharacteristicValue:
        return np.exp(1j * self.mean * t - self.var * t**2 / 2)[()]
