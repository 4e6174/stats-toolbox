import numpy as np
from numpy.typing import NDArray

from stats_toolbox.core import Distribution
from stats_toolbox.numpy_engine.checks import broadcast_with_shape
from stats_toolbox.typing import (
    BroadcastableFloat,
    CharacteristicValue,
    Density,
    Frequency,
    Probability,
    Shape,
    Value,
)


class MixtureDistribution(Distribution):
    distributions: list[Distribution]
    weights: NDArray[np.float64]
    _shape: Shape

    def __init__(self, distributions: list[Distribution], weights: list[float]):

        self.distributions = distributions
        self.weights = np.asarray(weights) / sum(weights)

        self._shape = broadcast_with_shape(
            (distribution.shape for distribution in distributions),
            (str(type(distribution)) for distribution in distributions),
        )

    def _average_over_weights(self, distrib_values: list[BroadcastableFloat]):
        (self.weights * np.concat(distrib_values, axis=0)).sum(axis=0)

    @property
    def shape(self) -> Shape:
        return self._shape

    @property
    def mean(self) -> BroadcastableFloat:
        return self._average_over_weights(
            [distrib.mean for distrib in self.distributions]
        )

    @property
    def var(self) -> BroadcastableFloat:
        intra_var = self._average_over_weights(
            [distrib.var for distrib in self.distributions]
        )
        extra_var = self._average_over_weights(
            [(distrib.mean - self.mean) ** 2 for distrib in self.distributions]
        )
        return intra_var + extra_var

    def _pdf(self, x: Value) -> Density:
        return self._average_over_weights(
            [distrib.pdf(x) for distrib in self.distributions]
        )

    def _cdf(self, x: Value) -> Probability:
        return self._average_over_weights(
            [distrib.cdf(x) for distrib in self.distributions]
        )

    def _icdf(self, x: Probability) -> Value:
        raise NotImplementedError("ICDF is not accessible for Mixture distribution")

    def _cf(self, t: Frequency) -> CharacteristicValue:
        return self._average_over_weights(
            [distrib.cf(t) for distrib in self.distributions]
        )
