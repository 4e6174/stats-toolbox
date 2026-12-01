from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from stats_toolbox._numpy_engine.checks import broadcast_with_shape, check_shapes
from stats_toolbox.distribution.core import Distribution
from stats_toolbox.distribution.utils import as_rng, read_only_array
from stats_toolbox.errors import InvalidArgumentError, UnsupportedOperationError
from stats_toolbox.typing import (
    BroadcastableFloat,
    CharacteristicValue,
    Density,
    Frequency,
    Probability,
    RngLike,
    Shape,
    Value,
)

MAX_NAMES_SHOWN = 3  # components listed in the default name


class MixtureDistribution(Distribution):
    """Weighted mixture of K distributions.

    The distributions and the weights broadcast together. The icdf is not available.

    Args:
        distributions (Sequence[Distribution]): Components of the mixture, at least one.
        weights (Sequence[BroadcastableFloat]): One non-negative weight per component, normalized to sum to 1.
    """

    _distributions: tuple[Distribution, ...]
    _weights: NDArray[np.float64]  # (*weights_shape, K), components on the last axis
    _shape: Shape

    def __init__(
        self,
        distributions: Sequence[Distribution],
        weights: Sequence[BroadcastableFloat],
    ):
        if len(distributions) == 0:
            raise InvalidArgumentError("A mixture needs at least one distribution")
        if len(weights) != len(distributions):
            raise InvalidArgumentError(
                f"Expected one weight per distribution, got {len(weights)} weights "
                f"for {len(distributions)} distributions"
            )

        self._distributions = tuple(distributions)
        self._weights = read_only_array(self._normalize_weights(weights))

        labels = [
            f"distribution {i} ({type(distrib).__name__})"
            for i, distrib in enumerate(self.distributions)
        ]
        self._shape = broadcast_with_shape(
            [distrib.shape for distrib in self.distributions]
            + [self.weights.shape[:-1]],
            labels + ["weights"],
        )

    @property
    def default_name(self) -> str:
        names = [distrib.name for distrib in self.distributions]
        if len(names) > MAX_NAMES_SHOWN:
            hidden = len(names) - MAX_NAMES_SHOWN
            names = names[:MAX_NAMES_SHOWN] + [f"... (+{hidden})"]
        return f"Mixture of {', '.join(names)}"

    @property
    def distributions(self) -> tuple[Distribution, ...]:
        """Components of the mixture."""
        return self._distributions

    @property
    def weights(self) -> NDArray[np.float64]:
        """Normalized weights. Shape (*weights_shape, K), components on the last axis."""
        return self._weights

    @staticmethod
    def _normalize_weights(
        weights: Sequence[BroadcastableFloat],
    ) -> NDArray[np.float64]:
        """Stack the weights on a last axis of size K, check them and normalize them to sum to 1."""
        arrays = [np.asarray(weight, dtype=np.float64) for weight in weights]
        weights_shape = broadcast_with_shape(
            [array.shape for array in arrays],
            [f"weight {i}" for i in range(len(arrays))],
        )
        stacked = np.stack(
            [np.broadcast_to(array, weights_shape) for array in arrays], axis=-1
        )

        if not np.isfinite(stacked).all():
            raise InvalidArgumentError("Weights must be finite")
        if (stacked < 0).any():
            raise InvalidArgumentError("Weights must be non-negative")
        total = stacked.sum(axis=-1, keepdims=True)
        if (total <= 0).any():
            raise InvalidArgumentError(
                "Weights must have a strictly positive sum over the distributions, for each element"
            )

        return stacked / total

    def _average_over_weights(self, values: list[BroadcastableFloat]) -> NDArray:
        """Weighted average of one value per distribution."""
        stacked = np.stack(np.broadcast_arrays(*values), axis=-1)
        return (self.weights * stacked).sum(axis=-1)

    @property
    def shape(self) -> Shape:
        return self._shape

    @property
    def _mean(self) -> BroadcastableFloat:
        return self._average_over_weights(
            [distrib.mean for distrib in self.distributions]
        )

    @property
    def _var(self) -> BroadcastableFloat:
        intra_var = self._average_over_weights(
            [distrib.var for distrib in self.distributions]
        )
        overall_mean = self._mean
        extra_var = self._average_over_weights(
            [(distrib.mean - overall_mean) ** 2 for distrib in self.distributions]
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
        raise UnsupportedOperationError.of("icdf", self)

    def _cf(self, t: Frequency) -> CharacteristicValue:
        return self._average_over_weights(
            [distrib.cf(t) for distrib in self.distributions]
        )

    def sample_broadcast(self, n: int, shape: Shape, rng: RngLike = None) -> Value:
        check_shapes(self.shape, shape, mode="broadcast_to")
        rng = as_rng(rng)
        cum_weights = np.cumsum(self.weights, axis=-1)

        # Sampling the distribution to use in each case
        v = rng.uniform(size=(n, *shape, 1))
        idx = np.minimum(
            (v >= cum_weights).sum(axis=-1, keepdims=True), len(self.distributions) - 1
        )

        # Independent draws of each distribution, at the full shape
        draws = np.stack(
            [distrib.sample_broadcast(n, shape, rng) for distrib in self.distributions],
            axis=-1,
        )

        # Select the chosen distribution for each value
        return np.take_along_axis(draws, idx, axis=-1)[..., 0]
