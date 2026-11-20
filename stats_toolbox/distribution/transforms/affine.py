import numpy as np

from stats_toolbox.distribution.core import Distribution
from stats_toolbox.numpy_engine.checks import broadcast_with_shape, check_shapes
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


class AffineTransformationDistribution(Distribution):
    """Affine transformation of a distribution : aX+b"""

    baseline_distribution: Distribution
    loc: BroadcastableFloat
    scale: BroadcastableFloat
    _shape: Shape

    def __init__(
        self,
        distribution: Distribution,
        loc: BroadcastableFloat,
        scale: BroadcastableFloat,
    ):
        self.baseline_distribution = distribution
        self.loc = loc
        self.scale = scale
        params_shape = broadcast_with_shape(
            (np.asarray(loc).shape, np.asarray(scale).shape), ("loc", "scale")
        )
        self._shape = broadcast_with_shape(
            (params_shape, distribution.shape),
            ("loc and scale", "baseline distribution"),
        )

    @property
    def shape(self) -> Shape:
        return self._shape

    @property
    def mean(self) -> BroadcastableFloat:
        return self.scale * self.baseline_distribution.mean + self.loc

    @property
    def var(self) -> BroadcastableFloat:
        return (self.scale**2) * self.baseline_distribution.var

    def _pdf(self, x: Value) -> Density:
        return self.baseline_distribution.pdf((x - self.loc) / self.scale) / np.abs(
            self.scale
        )

    def _cdf(self, x: Value) -> Probability:
        cdf = self.baseline_distribution.cdf((x - self.loc) / self.scale)
        return np.where(self.scale > 0, cdf, 1 - cdf)

    def _icdf(self, x: Probability) -> Value:
        return (
            self.scale
            * self.baseline_distribution.icdf(np.where(self.scale > 0, x, 1 - x))
            + self.loc
        )

    def _cf(self, t: Frequency) -> CharacteristicValue:
        return np.exp(1j * self.loc * t) * self.baseline_distribution.cf(self.scale * t)

    def sample_broadcast(self, n: int, shape: Shape, rng: RngLike = None) -> Value:
        check_shapes(self.shape, shape, mode="broadcast_to")
        baseline_samples = self.baseline_distribution.sample_broadcast(n, shape, rng)
        return self.scale * baseline_samples + self.loc
