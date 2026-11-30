from typing import ClassVar, Self

import numpy as np
from scipy.special import (
    betainc,
    betaincinv,
    betaln,
    erf,
    erfinv,
    gammainc,
    gammaincinv,
    gammaln,
    xlog1py,
    xlogy,
)

from stats_toolbox import labels
from stats_toolbox._numpy_engine.checks import check_sufficient_size
from stats_toolbox.distribution.core import support
from stats_toolbox.distribution.fit import FitMixin
from stats_toolbox.distribution.parametric.core import (
    Parameters,
    ParametricDistribution,
)
from stats_toolbox.distribution.utils import check_domain, check_finite, read_only_array
from stats_toolbox.errors import InvalidArgumentError, UnsupportedOperationError
from stats_toolbox.typing import (
    BroadcastableFloat,
    CharacteristicValue,
    Density,
    Frequency,
    Probability,
    Value,
)


@support(lower=0.0)
class Exponential(FitMixin, ParametricDistribution):
    """Exponential distribution on [0, +inf).

    Math:
        f(x) = exp(-x / mean) / mean

    Args:
        mean (BroadcastableFloat | None): Mean (inverse of the rate), strictly positive. If omitted, the
            distribution is not fitted: call fit before use.
    """

    _cls_default_name: ClassVar[str] = "Exponential"

    def __init__(self, mean: BroadcastableFloat | None = None):
        if mean is None:
            return
        self._params = Parameters({labels.MEAN: mean}, positive=[labels.MEAN])
        self._set_fitted()

    def fit(self, samples: Value) -> Self:
        """Fit by maximum likelihood, the mean being the empirical mean.

        Args:
            samples (Value): Observed samples, non negative. Shape (n_samples, *shape).

        Returns:
            Self: The fitted distribution.
        """
        samples = read_only_array(samples)
        check_sufficient_size(samples, axis=0, min_size=1)
        check_finite("samples", samples)
        check_domain("samples", samples, samples >= 0, "non negative")
        self._params = Parameters(
            {labels.MEAN: samples.mean(axis=0)}, positive=[labels.MEAN]
        )
        self._set_fitted()
        return self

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
    """Uniform distribution on [0, 1]. Use AffineTransformationDistribution for other intervals.

    Math:
        f(x) = 1
    """

    _cls_default_name: ClassVar[str] = "Uniform"

    def __init__(self):
        self._params = Parameters({})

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


class Dirac(ParametricDistribution):
    """Point mass at 0: X = 0 almost surely. Use AffineTransformationDistribution to move the atom.

    The density is not available, use the cdf or the characteristic function.

    Math:
        P(X = 0) = 1
    """

    _cls_default_name: ClassVar[str] = "Dirac"

    def __init__(self):
        self._params = Parameters({})

    @property
    def _mean(self) -> BroadcastableFloat:
        return 0.0

    @property
    def _var(self) -> BroadcastableFloat:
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


class Normal(FitMixin, ParametricDistribution):
    """Normal (gaussian) distribution.

    Math:
        f(x) = exp(-(x - mean)^2 / (2 * std^2)) / (std * sqrt(2 * pi))

    Args:
        mean (BroadcastableFloat | None): Mean. If omitted along with std, the distribution is not fitted: call
            fit before use.
        std (BroadcastableFloat | None): Standard deviation, strictly positive. If omitted along with mean, the
            distribution is not fitted: call fit before use.
    """

    _cls_default_name: ClassVar[str] = "Normal"

    def __init__(
        self,
        mean: BroadcastableFloat | None = None,
        std: BroadcastableFloat | None = None,
    ):
        if mean is None and std is None:
            return
        if mean is None or std is None:
            raise InvalidArgumentError(
                "mean and std must be given together, or both omitted to fit the distribution"
            )
        self._params = Parameters(
            {labels.MEAN: mean, labels.STD: std}, positive=[labels.STD]
        )
        self._set_fitted()

    def fit(self, samples: Value) -> Self:
        """Fit by maximum likelihood: the mean is the empirical mean, the std the empirical standard deviation
        (biased estimator, normalized by n).

        Args:
            samples (Value): Observed samples, not all equal. Shape (n_samples, *shape).

        Returns:
            Self: The fitted distribution.
        """
        samples = read_only_array(samples)
        check_sufficient_size(samples, axis=0, min_size=2)
        check_finite("samples", samples)
        self._params = Parameters(
            {labels.MEAN: samples.mean(axis=0), labels.STD: samples.std(axis=0)},
            positive=[labels.STD],
        )
        self._set_fitted()
        return self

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


@support(lower=0.0)
class Gamma(ParametricDistribution):
    """Gamma distribution on [0, +inf).

    Math:
        f(x) = x^(alpha - 1) * exp(-x / theta) / (Gamma(alpha) * theta^alpha)

    Args:
        alpha (BroadcastableFloat): Shape parameter, strictly positive.
        theta (BroadcastableFloat): Scale parameter (not rate), strictly positive.
    """

    _cls_default_name: ClassVar[str] = "Gamma"

    def __init__(self, alpha: BroadcastableFloat, theta: BroadcastableFloat):
        self._params = Parameters(
            {labels.ALPHA: alpha, labels.THETA: theta},
            positive=[labels.ALPHA, labels.THETA],
        )

    @property
    def _alpha(self) -> BroadcastableFloat:
        return self.params.get(labels.ALPHA)

    @property
    def _theta(self) -> BroadcastableFloat:
        return self.params.get(labels.THETA)

    @property
    def _mean(self) -> BroadcastableFloat:
        return self._alpha * self._theta

    @property
    def _var(self) -> BroadcastableFloat:
        return self._alpha * self._theta**2

    def _pdf(self, x: Value) -> Density:
        # Log-space against the overflow of Gamma(alpha). xlogy is 0 for alpha = 1, even at x = 0
        alpha, theta = self._alpha, self._theta
        return np.exp(
            xlogy(alpha - 1, x) - x / theta - gammaln(alpha) - alpha * np.log(theta)
        )

    def _cdf(self, x: Value) -> Probability:
        return gammainc(self._alpha, x / self._theta)

    def _icdf(self, x: Probability) -> Value:
        return self._theta * gammaincinv(self._alpha, x)

    def _cf(self, t: Frequency) -> CharacteristicValue:
        # Principal branch: 1 - i theta t has a positive real part, so the power is continuous in t
        return (1 - 1j * self._theta * t) ** (-self._alpha)


@support(lower=0.0, upper=1.0)
class Beta(ParametricDistribution):
    """Beta distribution on [0, 1]. The characteristic function is not available.

    Math:
        f(x) = x^(alpha - 1) * (1 - x)^(beta - 1) / B(alpha, beta)

    Args:
        alpha (BroadcastableFloat): First shape parameter, strictly positive.
        beta (BroadcastableFloat): Second shape parameter, strictly positive.
    """

    _cls_default_name: ClassVar[str] = "Beta"

    def __init__(self, alpha: BroadcastableFloat, beta: BroadcastableFloat):
        self._params = Parameters(
            {labels.ALPHA: alpha, labels.BETA: beta},
            positive=[labels.ALPHA, labels.BETA],
        )

    @property
    def _alpha(self) -> BroadcastableFloat:
        return self.params.get(labels.ALPHA)

    @property
    def _beta(self) -> BroadcastableFloat:
        return self.params.get(labels.BETA)

    @property
    def _mean(self) -> BroadcastableFloat:
        return self._alpha / (self._alpha + self._beta)

    @property
    def _var(self) -> BroadcastableFloat:
        alpha, beta = self._alpha, self._beta
        return alpha * beta / ((alpha + beta) ** 2 * (alpha + beta + 1))

    def _pdf(self, x: Value) -> Density:
        # Log-space against the overflow of B(alpha, beta). xlogy and xlog1py are 0 for a shape equal to 1,
        # even at the bounds
        alpha, beta = self._alpha, self._beta
        return np.exp(xlogy(alpha - 1, x) + xlog1py(beta - 1, -x) - betaln(alpha, beta))

    def _cdf(self, x: Value) -> Probability:
        return betainc(self._alpha, self._beta, x)

    def _icdf(self, x: Probability) -> Value:
        return betaincinv(self._alpha, self._beta, x)

    def _cf(self, t: Frequency) -> CharacteristicValue:
        raise UnsupportedOperationError.of("cf", self)
