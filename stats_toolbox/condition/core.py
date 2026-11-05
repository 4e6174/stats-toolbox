from dataclasses import dataclass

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


@dataclass(frozen=True)
class Bounds:
    lower: BroadcastableFloat = -np.inf
    upper: BroadcastableFloat = np.inf

    def __post_init__(self):
        # Frozen dataclass: attributes are converted through object.__setattr__
        object.__setattr__(self, "lower", np.asarray(self.lower, dtype=np.float64))
        object.__setattr__(self, "upper", np.asarray(self.upper, dtype=np.float64))
        broadcast_with_shape(
            self.lower.shape,
            self.upper.shape,
            x_label="lower bound",
            dist_label="upper bound",
        )
        if not np.all(self.lower < self.upper):
            raise ValueError("Lower bound must be strictly lesser than upper bound")

    @property
    def shape(self) -> Shape:
        return np.broadcast_shapes(self.lower.shape, self.upper.shape)


class BoundedDistribution(Distribution):
    """Baseline distribution conditioned by bounds.

    The bounds broadcast with the baseline distribution and can enlarge it: element [i, j, ...] is the
    baseline element of the same index (right-aligned) conditioned by the bounds [i, j, ...]. Elements of an
    enlarged baseline are independent copies.
    """

    baseline_distribution: Distribution
    bounds: Bounds
    _shape: Shape

    def __init__(self, distribution: Distribution, bounds: Bounds):
        self.baseline_distribution = distribution
        self.bounds = bounds
        self._shape = broadcast_with_shape(
            bounds.shape,
            distribution.shape,
            x_label="bounds",
            dist_label="baseline distribution",
        )

    @property
    def shape(self) -> Shape:
        return self._shape

    def _baseline_cdf_at(self, bound: NDArray, infinite_value: float) -> NDArray:
        """Baseline cdf at a bound. Shape broadcast(bound.shape, baseline.shape), possibly smaller than self.shape"""
        infinite_mask = np.isinf(bound)
        baseline_cdf = self.baseline_distribution.cdf(np.where(infinite_mask, 0, bound))
        return np.where(infinite_mask, infinite_value, baseline_cdf)

    # Not cached: the parameters of the baseline can change after construction (only its shape is fixed)
    @property
    def lower_cdf(self) -> Probability:
        return self._baseline_cdf_at(self.bounds.lower, infinite_value=0)

    @property
    def upper_cdf(self) -> Probability:
        return self._baseline_cdf_at(self.bounds.upper, infinite_value=1)

    def _cf(self, t: Frequency) -> CharacteristicValue:
        raise NotImplementedError(
            "Characteristic function is not accessible for Truncated and Censored Distributions"
        )


class TruncatedDistribution(BoundedDistribution):
    def __init__(self, distribution: Distribution, bounds: Bounds):
        super().__init__(distribution, bounds)
        if not np.all(self.mass > 0):
            raise ValueError(
                "Baseline distribution has no probability mass within the bounds"
            )

    @property
    def mass(self) -> Probability:
        """Probability mass of the baseline distribution within the bounds"""
        return self.upper_cdf - self.lower_cdf

    @property
    def mean(self) -> BroadcastableFloat:
        raise NotImplementedError(
            "Mean property is not accessible for Truncated Distribution"
        )

    @property
    def var(self) -> BroadcastableFloat:
        raise NotImplementedError(
            "Var property is not accessible for Truncated Distribution"
        )

    def _pdf(self, x: Value) -> Density:
        inside_mask = (x >= self.bounds.lower) & (x <= self.bounds.upper)
        baseline_pdf = self.baseline_distribution.pdf(x)
        return np.where(inside_mask, baseline_pdf / self.mass, 0)

    def _cdf(self, x: Value) -> Probability:
        lower_cdf = self.lower_cdf
        mass = self.upper_cdf - lower_cdf
        clipped_x = np.clip(x, self.bounds.lower, self.bounds.upper)
        baseline_cdf = self.baseline_distribution.cdf(clipped_x)
        return np.clip((baseline_cdf - lower_cdf) / mass, 0, 1)

    def _icdf(self, x: Probability) -> Value:
        lower_cdf = self.lower_cdf
        mass = self.upper_cdf - lower_cdf
        return self.baseline_distribution.icdf(lower_cdf + x * mass)


class CensoredDistribution(BoundedDistribution):
    @property
    def mean(self) -> BroadcastableFloat:
        raise NotImplementedError(
            "Mean property is not accessible for Censored Distribution"
        )

    @property
    def var(self) -> BroadcastableFloat:
        raise NotImplementedError(
            "Var property is not accessible for Censored Distribution"
        )

    def _pdf(self, x: Value) -> Density:
        raise NotImplementedError("PDF is not accessible for Censored Distribution")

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

    def sample(self, n: int) -> Value:
        if self.shape == self.baseline_distribution.shape:
            # Clipping baseline samples avoids relying on the baseline ICDF
            baseline_samples = self.baseline_distribution.sample(n)
            return np.clip(baseline_samples, self.bounds.lower, self.bounds.upper)

        # Bounds enlarge the baseline: broadcasting baseline samples would correlate the copies,
        # so each element is sampled independently by inverse transform
        try:
            return super().sample(n)
        except NotImplementedError as error:
            raise NotImplementedError(
                f"Cannot sample a Censored Distribution whose bounds enlarge the shape of its baseline "
                f"({self.baseline_distribution.shape} to {self.shape}): it requires the ICDF of the baseline, "
                f"which is not accessible for {type(self.baseline_distribution).__name__}"
            ) from error
