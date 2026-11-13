import numpy as np
from scipy.special import erf, erfinv

from stats_toolbox import labels
from stats_toolbox.parametric.core import (
    Parameters,
    ParametricDistribution,
    support,
)
from stats_toolbox.typing import (
    BroadcastableFloat,
    CharacteristicValue,
    Density,
    Frequency,
    Probability,
    Value,
)


@support(lower=0.0)
class Exponential(ParametricDistribution):
    def __init__(self, mean: BroadcastableFloat):

        self.params = Parameters({labels.MEAN: mean})

    @property
    def _mean(self) -> BroadcastableFloat:
        return self.params.get(labels.MEAN)

    @property
    def _var(self) -> BroadcastableFloat:
        return self.params.get(labels.MEAN) ** 2

    def _pdf(self, x: Value) -> Density:
        return (1 / self._mean) * np.exp(-x / self._mean)

    def _cdf(self, x: Value) -> Probability:
        return 1 - np.exp(-x / self._mean)

    def _icdf(self, x: Probability) -> Value:
        return -np.log(1 - x) * self._mean

    def _cf(self, t: Frequency) -> CharacteristicValue:
        return 1 / (1 - 1j * self._mean * t)


@support(lower=0.0, upper=1.0)
class Uniform(ParametricDistribution):
    """Uniform distribution on [0, 1], without parameters: its shape is ()"""

    def __init__(self):
        self.params = Parameters({})

    @property
    def _mean(self) -> BroadcastableFloat:
        return 0.5

    @property
    def _var(self) -> BroadcastableFloat:
        return 1 / 12

    def _pdf(self, x: Value) -> Density:
        return np.ones_like(x)

    def _cdf(self, x: Value) -> Probability:
        return x

    def _icdf(self, x: Probability) -> Value:
        return x

    def _cf(self, t: Frequency) -> CharacteristicValue:
        # (exp(it) - 1) / (it) = exp(it/2) * sin(t/2) / (t/2), np.sinc handling the limit 1 at t = 0
        return np.exp(0.5j * t) * np.sinc(t / (2 * np.pi))


class Normal(ParametricDistribution):
    def __init__(self, mean: BroadcastableFloat, std: BroadcastableFloat):
        self.params = Parameters({labels.MEAN: mean, labels.STD: std})

    @property
    def _mean(self) -> BroadcastableFloat:
        return self.params.get(labels.MEAN)

    @property
    def _var(self) -> BroadcastableFloat:
        return self.params.get(labels.STD) ** 2

    def _pdf(self, x: Value) -> Density:
        return (1 / np.sqrt(2 * np.pi * self._var)) * np.exp(
            -((x - self._mean) ** 2) / (2 * self._var)
        )

    def _cdf(self, x: Value) -> Probability:
        return (1 / 2) * (1 + erf((x - self._mean) / (np.sqrt(2 * self._var))))

    def _icdf(self, x: Probability) -> Value:
        return self._mean + np.sqrt(2 * self._var) * erfinv(2 * x - 1)

    def _cf(self, t: Frequency) -> CharacteristicValue:
        return np.exp(1j * self._mean * t - self._var * t**2 / 2)
