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
from stats_toolbox.parametric.core import (
    Parameters,
    ParametricDistribution,
    support,
)
from stats_toolbox.typing import (
    BroadcastableFloat,
    CharacteristicValue,
    Density,
    Frequency,
    Probability,
    Value,
)


@support(lower=0.0)
class Exponential(ParametricDistribution):
    def __init__(self, mean: BroadcastableFloat):

        self.params = Parameters({labels.MEAN: mean})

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
    """Uniform distribution on [0, 1], without parameters: its shape is ()"""

    def __init__(self):
        self.params = Parameters({})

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


class Normal(ParametricDistribution):
    def __init__(self, mean: BroadcastableFloat, std: BroadcastableFloat):
        self.params = Parameters({labels.MEAN: mean, labels.STD: std})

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
    """
    Gamma distribution of shape alpha > 0 and scale theta > 0 (not rate), of mean alpha * theta.

    At x = 0, the pdf is +inf for alpha < 1, 1 / theta for alpha = 1 and 0 for alpha > 1.
    The parameters are not validated: non-positive values give nan or meaningless results.
    """

    def __init__(self, alpha: BroadcastableFloat, theta: BroadcastableFloat):
        self.params = Parameters({labels.ALPHA: alpha, labels.THETA: theta})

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
    """
    Beta distribution of shapes alpha > 0 and beta > 0 on [0, 1], of mean alpha / (alpha + beta).

    At x = 0, the pdf is +inf for alpha < 1, beta for alpha = 1 and 0 for alpha > 1. Symmetrically at x = 1,
    it is +inf for beta < 1, alpha for beta = 1 and 0 for beta > 1.
    The characteristic function is not available: its closed form 1F1(alpha; alpha + beta; it) is not accurate
    in scipy.special.hyp1f1 for a complex argument as soon as alpha + beta or |t| is large.
    The parameters are not validated: non-positive values give nan or meaningless results.
    """

    def __init__(self, alpha: BroadcastableFloat, beta: BroadcastableFloat):
        self.params = Parameters({labels.ALPHA: alpha, labels.BETA: beta})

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
        raise NotImplementedError(
            "Characteristic function is not accessible for Beta distributions"
        )
