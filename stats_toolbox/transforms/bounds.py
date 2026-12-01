from dataclasses import dataclass
from functools import cached_property

import numpy as np
from numpy.typing import NDArray

from stats_toolbox._numpy_engine.checks import broadcast_with_shape, check_shapes
from stats_toolbox.distribution.approx import LinearApproxDistribution
from stats_toolbox.distribution.core import Distribution
from stats_toolbox.distribution.utils import read_only_array
from stats_toolbox.errors import InvalidArgumentError, UnsupportedOperationError
from stats_toolbox.logger import logger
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


@dataclass(frozen=True)
class Bounds:
    """Interval bounds, possibly infinite, broadcast together.

    Args:
        lower (BroadcastableFloat): Lower bound, -inf by default.
        upper (BroadcastableFloat): Upper bound, +inf by default.
    """

    lower: BroadcastableFloat = -np.inf
    upper: BroadcastableFloat = np.inf

    def __post_init__(self):
        # Frozen dataclass: attributes are converted through object.__setattr__
        object.__setattr__(self, "lower", read_only_array(self.lower))
        object.__setattr__(self, "upper", read_only_array(self.upper))
        broadcast_with_shape(
            (self.lower.shape, self.upper.shape), ("lower bound", "upper bound")
        )
        if not np.all(self.lower < self.upper):
            raise InvalidArgumentError(
                "Lower bound must be strictly lesser than upper bound"
            )

    @property
    def shape(self) -> Shape:
        """Broadcast shape of the bounds."""
        return np.broadcast_shapes(self.lower.shape, self.upper.shape)


class BoundedDistribution(Distribution):
    """Base class of the distributions restricting a baseline distribution to bounds.

    The bounds broadcast with the baseline distribution and can enlarge its shape. The characteristic function
    is not available.

    Args:
        distribution (Distribution): Baseline distribution X.
        bounds (Bounds): Bounds of the restriction.
    """

    _baseline_distribution: Distribution
    _bounds: Bounds
    _shape: Shape

    def __init__(self, distribution: Distribution, bounds: Bounds):
        self._baseline_distribution = distribution
        self._bounds = bounds
        self._shape = broadcast_with_shape(
            (bounds.shape, distribution.shape), ("bounds", "baseline distribution")
        )

    @property
    def baseline_distribution(self) -> Distribution:
        """Baseline distribution X."""
        return self._baseline_distribution

    @property
    def bounds(self) -> Bounds:
        """Bounds of the restriction."""
        return self._bounds

    @property
    def shape(self) -> Shape:
        return self._shape

    def _baseline_cdf_at(self, bound: NDArray, infinite_value: float) -> NDArray:
        """Baseline cdf at a bound, infinite_value being used at infinite bounds."""
        infinite_mask = np.isinf(bound)
        baseline_cdf = self.baseline_distribution.cdf(np.where(infinite_mask, 0, bound))
        return read_only_array(np.where(infinite_mask, infinite_value, baseline_cdf))

    # Cached: the distribution is immutable. A LinearApprox baseline modified after construction is not followed
    @cached_property
    def lower_cdf(self) -> Probability:
        """Baseline cdf at the lower bound."""
        return self._baseline_cdf_at(self.bounds.lower, infinite_value=0)

    @cached_property
    def upper_cdf(self) -> Probability:
        """Baseline cdf at the upper bound."""
        return self._baseline_cdf_at(self.bounds.upper, infinite_value=1)

    def _cf(self, t: Frequency) -> CharacteristicValue:
        raise UnsupportedOperationError.of("cf", self)


class TruncatedDistribution(BoundedDistribution):
    """Distribution of X conditioned on lower <= X <= upper. The mean and variance are not available.

    For a baseline with atoms, conditions on lower < X <= upper: an atom at lower is excluded, an atom at upper
    is kept.

    Args:
        distribution (Distribution): Baseline distribution X, with a positive probability mass within the bounds.
        bounds (Bounds): Bounds of the conditioning.
    """

    def __init__(self, distribution: Distribution, bounds: Bounds):
        super().__init__(distribution, bounds)
        if isinstance(distribution, LinearApproxDistribution):
            logger.warning(
                "TruncatedDistribution built on a LinearApproxDistribution: methods set on the baseline after "
                "construction modify it in place but are not taken into account in the truncation computations"
            )
        if not np.all(self.mass > 0):
            raise InvalidArgumentError(
                "Baseline distribution has no probability mass within the bounds"
            )

    @property
    def default_name(self) -> str:
        return f"Truncated {self.baseline_distribution.name}"

    @cached_property
    def mass(self) -> Probability:
        """Probability mass of the baseline distribution within the bounds."""
        return read_only_array(self.upper_cdf - self.lower_cdf)

    @property
    def _mean(self) -> BroadcastableFloat:
        raise UnsupportedOperationError.of("mean", self)

    @property
    def _var(self) -> BroadcastableFloat:
        raise UnsupportedOperationError.of("var", self)

    def _pdf(self, x: Value) -> Density:
        inside_mask = (x >= self.bounds.lower) & (x <= self.bounds.upper)
        baseline_pdf = self.baseline_distribution.pdf(x)
        return np.where(inside_mask, baseline_pdf / self.mass, 0)

    def _cdf(self, x: Value) -> Probability:
        clipped_x = np.clip(x, self.bounds.lower, self.bounds.upper)
        baseline_cdf = self.baseline_distribution.cdf(clipped_x)
        return np.clip((baseline_cdf - self.lower_cdf) / self.mass, 0, 1)

    def _icdf(self, x: Probability) -> Value:
        return self.baseline_distribution.icdf(self.lower_cdf + x * self.mass)


class CensoredDistribution(BoundedDistribution):
    """Distribution of X clipped to the bounds: min(max(X, lower), upper).

    Finite bounds carry point masses, so the pdf, mean and variance are not available.

    Args:
        distribution (Distribution): Baseline distribution X.
        bounds (Bounds): Bounds of the clipping.
    """

    @property
    def default_name(self) -> str:
        return f"Censored {self.baseline_distribution.name}"

    @property
    def _mean(self) -> BroadcastableFloat:
        raise UnsupportedOperationError.of("mean", self)

    @property
    def _var(self) -> BroadcastableFloat:
        raise UnsupportedOperationError.of("var", self)

    def _pdf(self, x: Value) -> Density:
        raise UnsupportedOperationError.of("pdf", self)

    def _cdf(self, x: Value) -> Probability:
        baseline_cdf = self.baseline_distribution.cdf(x)
        return np.where(
            x < self.bounds.lower,
            0,
            np.where(x >= self.bounds.upper, 1, baseline_cdf),
        )

    def _icdf(self, x: Probability) -> Value:
        baseline_icdf = self.baseline_distribution.icdf(x)
        return np.clip(baseline_icdf, self.bounds.lower, self.bounds.upper)

    def sample_broadcast(self, n: int, shape: Shape, rng: RngLike = None) -> Value:
        check_shapes(self.shape, shape, mode="broadcast_to")
        baseline_samples = self.baseline_distribution.sample_broadcast(n, shape, rng)
        return np.clip(baseline_samples, self.bounds.lower, self.bounds.upper)
