import numpy as np
from numpy.typing import NDArray

from stats_toolbox._numpy_engine.checks import broadcast_with_shape, check_shapes
from stats_toolbox.distribution.core import Distribution
from stats_toolbox.distribution.utils import (
    check_domain,
    check_finite,
    read_only_array,
)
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
    """Affine transformation scale * X + loc of a distribution.

    loc and scale broadcast with the baseline distribution.

    Args:
        distribution (Distribution): Baseline distribution X.
        loc (BroadcastableFloat): Shift, finite.
        scale (BroadcastableFloat): Factor, finite and non zero. A negative scale flips the distribution.
    """

    _baseline_distribution: Distribution
    _loc: NDArray[np.float64]
    _scale: NDArray[np.float64]
    _shape: Shape

    def __init__(
        self,
        distribution: Distribution,
        loc: BroadcastableFloat,
        scale: BroadcastableFloat,
    ):
        loc, scale = read_only_array(loc), read_only_array(scale)
        check_finite("loc", loc)
        check_finite("scale", scale)
        check_domain("scale", scale, scale != 0, "non zero")
        self._baseline_distribution = distribution
        self._loc = loc
        self._scale = scale
        params_shape = broadcast_with_shape((loc.shape, scale.shape), ("loc", "scale"))
        self._shape = broadcast_with_shape(
            (params_shape, distribution.shape),
            ("loc and scale", "baseline distribution"),
        )

    @property
    def default_name(self) -> str:
        return f"Affine Transformed {self.baseline_distribution.name}"

    @property
    def baseline_distribution(self) -> Distribution:
        """Baseline distribution X."""
        return self._baseline_distribution

    @property
    def loc(self) -> NDArray[np.float64]:
        """Shift."""
        return self._loc

    @property
    def scale(self) -> NDArray[np.float64]:
        """Factor."""
        return self._scale

    @property
    def shape(self) -> Shape:
        return self._shape

    @property
    def mean(self) -> BroadcastableFloat:
        # Read-only view: copy before modifying
        mean = self.scale * self.baseline_distribution.mean + self.loc
        return np.broadcast_to(mean, self.shape)[()]

    @property
    def var(self) -> BroadcastableFloat:
        # Read-only view: copy before modifying
        var = (self.scale**2) * self.baseline_distribution.var
        return np.broadcast_to(var, self.shape)[()]

    def _pdf(self, x: Value) -> Density:
        return self.baseline_distribution.pdf((x - self.loc) / self.scale) / np.abs(
            self.scale
        )

    def _cdf(self, x: Value) -> Probability:
        y = (x - self.loc) / self.scale
        # scale < 0: P(X >= y) = 1 - P(X < y), and P(X < y) is the cdf at the float just below y,
        # exact for a baseline with atoms
        y_left = np.where(self.scale > 0, y, np.nextafter(y, -np.inf))
        cdf = self.baseline_distribution.cdf(y_left)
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
