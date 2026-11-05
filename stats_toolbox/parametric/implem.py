import numpy as np
from numpy.typing import NDArray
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
    def _mean(self) -> NDArray[np.float64]:
        return self.params.get(labels.MEAN)

    @property
    def _var(self) -> NDArray[np.float64]:
        return self.params.get(labels.MEAN) ** 2

    def _pdf(self, x: Value) -> Density:
        return (1 / self._mean) * np.exp(-x / self._mean)

    def _cdf(self, x: Value) -> Probability:
        return 1 - np.exp(-x / self._mean)

    def _icdf(self, x: Probability) -> Value:
        return -np.log(1 - x) * self._mean

    def _cf(self, t: Frequency) -> CharacteristicValue:
        return 1 / (1 - 1j * self._mean * t)


class Normal(ParametricDistribution):
    def __init__(self, mean: BroadcastableFloat, std: BroadcastableFloat):
        self.params = Parameters({labels.MEAN: mean, labels.STD: std})

    @property
    def _mean(self) -> NDArray[np.float64]:
        return self.params.get(labels.MEAN)

    @property
    def _var(self) -> NDArray[np.float64]:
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
