from typing import ClassVar, Self

import numpy as np
from scipy.special import (
    betainc,
    betaincinv,
    betaln,
    erf,
    erfinv,
    expit,
    gammainc,
    gammaincinv,
    gammaln,
    logit,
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


@support(lower=0.0, open_lower=True)
class LogNormal(FitMixin, ParametricDistribution):
    """Log-normal distribution on [0, +inf): exp(X) for X normal. The characteristic function is not available.

    mu and sigma are the mean and standard deviation of the logarithm of the variable, not of the variable itself.

    Math:
        f(x) = exp(-(ln(x) - mu)^2 / (2 * sigma^2)) / (x * sigma * sqrt(2 * pi))

    Args:
        mu (BroadcastableFloat | None): Mean of the logarithm. exp(mu) is the median and a scale. If omitted along
            with sigma, the distribution is not fitted: call fit before use.
        sigma (BroadcastableFloat | None): Standard deviation of the logarithm, strictly positive. If omitted along
            with mu, the distribution is not fitted: call fit before use.
    """

    _cls_default_name: ClassVar[str] = "LogNormal"

    def __init__(
        self,
        mu: BroadcastableFloat | None = None,
        sigma: BroadcastableFloat | None = None,
    ):
        if mu is None and sigma is None:
            return
        if mu is None or sigma is None:
            raise InvalidArgumentError(
                "mu and sigma must be given together, or both omitted to fit the distribution"
            )
        self._params = Parameters(
            {labels.MU: mu, labels.SIGMA: sigma}, positive=[labels.SIGMA]
        )
        self._set_fitted()

    def fit(self, samples: Value) -> Self:
        """Fit by maximum likelihood: mu and sigma are the empirical mean and standard deviation (biased estimator,
        normalized by n) of the logarithm of the samples.

        Args:
            samples (Value): Observed samples, strictly positive, not all equal. Shape (n_samples, *shape).

        Returns:
            Self: The fitted distribution.
        """
        samples = read_only_array(samples)
        check_sufficient_size(samples, axis=0, min_size=2)
        check_finite("samples", samples)
        check_domain("samples", samples, samples > 0, "strictly positive")
        log_samples = np.log(samples)
        self._params = Parameters(
            {
                labels.MU: log_samples.mean(axis=0),
                labels.SIGMA: log_samples.std(axis=0),
            },
            positive=[labels.SIGMA],
        )
        self._set_fitted()
        return self

    @property
    def _mu(self) -> BroadcastableFloat:
        return self.params.get(labels.MU)

    @property
    def _sigma(self) -> BroadcastableFloat:
        return self.params.get(labels.SIGMA)

    @property
    def _mean(self) -> BroadcastableFloat:
        return np.exp(self._mu + self._sigma**2 / 2)

    @property
    def _var(self) -> BroadcastableFloat:
        # expm1 against the cancellation of exp(sigma^2) - 1 for a small sigma
        return np.expm1(self._sigma**2) * np.exp(2 * self._mu + self._sigma**2)

    def _pdf(self, x: Value) -> Density:
        return np.exp(-((np.log(x) - self._mu) ** 2) / (2 * self._sigma**2)) / (
            x * self._sigma * np.sqrt(2 * np.pi)
        )

    def _cdf(self, x: Value) -> Probability:
        return (1 / 2) * (1 + erf((np.log(x) - self._mu) / (np.sqrt(2) * self._sigma)))

    def _icdf(self, x: Probability) -> Value:
        return np.exp(self._mu + np.sqrt(2) * self._sigma * erfinv(2 * x - 1))

    def _cf(self, t: Frequency) -> CharacteristicValue:
        raise UnsupportedOperationError.of("cf", self)


@support(lower=0.0, open_lower=True)
class LogLogistic(ParametricDistribution):
    """Log-logistic distribution on [0, +inf): the logarithm of the variable follows a logistic distribution. The
    characteristic function is not available.

    The mean is finite for beta > 1 and the variance for beta > 2: they are infinite otherwise.

    Math:
        f(x) = (beta / alpha) * (x / alpha)^(beta - 1) / (1 + (x / alpha)^beta)^2

    Args:
        alpha (BroadcastableFloat): Scale parameter and median, strictly positive.
        beta (BroadcastableFloat): Shape parameter, strictly positive. The tail decreases as x^(-beta).
    """

    _cls_default_name: ClassVar[str] = "LogLogistic"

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
        # E[X] = alpha * (pi / beta) / sin(pi / beta), and sinc(u) = sin(pi u) / (pi u). Infinite for beta <= 1,
        # where beta is replaced by a valid value to avoid a division by zero
        finite = self._beta > 1
        beta = np.where(finite, self._beta, 2.0)
        return np.where(finite, self._alpha / np.sinc(1 / beta), np.inf)

    @property
    def _var(self) -> BroadcastableFloat:
        # Infinite for beta <= 2 (the mean is not even defined for beta <= 1)
        finite = self._beta > 2
        beta = np.where(finite, self._beta, 3.0)
        return np.where(
            finite,
            self._alpha**2 * (1 / np.sinc(2 / beta) - 1 / np.sinc(1 / beta) ** 2),
            np.inf,
        )

    def _pdf(self, x: Value) -> Density:
        # Log-space against the overflow of (x / alpha)^beta
        log_ratio = np.log(x / self._alpha)
        return (self._beta / self._alpha) * np.exp(
            (self._beta - 1) * log_ratio - 2 * np.logaddexp(0, self._beta * log_ratio)
        )

    def _cdf(self, x: Value) -> Probability:
        return expit(self._beta * np.log(x / self._alpha))

    def _icdf(self, x: Probability) -> Value:
        return self._alpha * np.exp(logit(x) / self._beta)

    def _cf(self, t: Frequency) -> CharacteristicValue:
        raise UnsupportedOperationError.of("cf", self)
