from typing import ClassVar

import numpy as np

from stats_toolbox.distribution.core import support
from stats_toolbox.distribution.standard.core import StandardDistribution
from stats_toolbox.errors import UnsupportedOperationError
from stats_toolbox.typing import (
    CharacteristicValue,
    Density,
    Frequency,
    Probability,
    Value,
)


@support(lower=0.0, upper=1.0)
class Uniform(StandardDistribution):
    """Uniform distribution on [0, 1]. Use AffineTransformationDistribution for other intervals.

    Math:
        f(x) = 1
    """

    _cls_default_name: ClassVar[str] = "Uniform"

    @property
    def _mean(self) -> float:
        return 0.5

    @property
    def _var(self) -> float:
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


class Dirac(StandardDistribution):
    """Point mass at 0: X = 0 almost surely. Use AffineTransformationDistribution to move the atom.

    The density is not available, use the cdf or the characteristic function.

    Math:
        P(X = 0) = 1
    """

    _cls_default_name: ClassVar[str] = "Dirac"

    @property
    def _mean(self) -> float:
        return 0.0

    @property
    def _var(self) -> float:
        return 0.0

    def _pdf(self, x: Value) -> Density:
        raise UnsupportedOperationError.of("pdf", self, "point mass, use cdf or cf")

    def _cdf(self, x: Value) -> Probability:
        # Right-continuous: P(X <= x)
        return np.where(x >= 0, 1.0, 0.0)

    def _icdf(self, x: Probability) -> Value:
        # Generalized inverse inf{x : F(x) >= p}, 0 on [0, 1]
        return np.zeros_like(x)

    def _cf(self, t: Frequency) -> CharacteristicValue:
        return np.ones_like(t, dtype=np.complex128)
