from itertools import combinations
from typing import ClassVar, Self

import numpy as np
from numpy.typing import NDArray
from scipy.stats import kendalltau

from stats_toolbox._mixins import FitMixin
from stats_toolbox._numpy_engine.checks import check_sufficient_size
from stats_toolbox.copula.core import Copula, check_dim
from stats_toolbox.errors import InvalidArgumentError, ShapeError
from stats_toolbox.typing import (
    BroadcastableFloat,
    Density,
    Probability,
    RngLike,
    Shape,
    Value,
)
from stats_toolbox.utils import (
    as_rng,
    check_domain,
    check_finite,
    check_positive,
    read_only_array,
)


class ClaytonCopula(FitMixin, Copula):
    """Clayton copula of parameter theta > 0, which models a dependence in the lower tail.

    Math:
        C(u) = S^(-1/theta), with S = sum_i u_i^(-theta) - d + 1
        c(u) = prod_{k=0}^{d-1} (1 + k theta) prod_i u_i^(-(1 + theta)) S^(-(d + 1/theta))
        tau_ij = theta / (theta + 2)

    Args:
        theta (BroadcastableFloat | None): Parameter, strictly positive. Its shape is the shape of the copula. If
            omitted, the copula is not fitted: call fit before use.
        dim (int | None): Dimension, an integer at least 2. Given along with theta, or omitted along with it: the
            dimension of a copula to fit is taken from the samples.
    """

    _cls_default_name: ClassVar[str] = "ClaytonCopula"

    def __init__(
        self, theta: BroadcastableFloat | None = None, dim: int | None = None
    ) -> None:
        if theta is None and dim is None:
            return
        if theta is None or dim is None:
            raise InvalidArgumentError(
                "theta and dim must be given together, or both omitted to fit the copula"
            )
        theta = read_only_array(theta)
        check_positive("theta", theta)
        self._dim = check_dim(dim)
        self._theta = theta
        self._set_fitted()

    def fit(self, samples: Value) -> Self:
        """Fit by inversion of Kendall's tau: theta = 2 tau / (1 - tau), where tau is the mean of the empirical
        Kendall's tau (with the correction for ties) of the pairs of coordinates. The dimension of the copula is
        taken from the samples.

        This is a method of moments, not the maximum likelihood estimator: the likelihood of the Clayton copula
        has no closed form maximizer, and no numerical optimization is done here. The estimate is consistent but
        less efficient than the maximum likelihood, especially for a strong dependence.

        The samples are on the scale of the copula: give pseudo-observations, see pseudo_observations, when the
        marginals are unknown. The ranks are all that matters, so the estimate does not depend on the marginals.

        Args:
            samples (Value): Observations, at least 2 of them, with a positive mean tau (the Clayton copula only
                models a positive dependence). Shape (dim, n_samples, *shape).

        Returns:
            Self: The fitted copula.

        Raises:
            ShapeError: If the samples have no axis 0 of size at least 2, or fewer than 2 observations.
            InvalidArgumentError: If the samples are not finite, or the tau of an element is not in (0, 1)
                (constant or negatively dependent samples).
        """
        samples = read_only_array(samples)
        if samples.ndim < 2 or samples.shape[0] < 2:
            raise ShapeError(
                f"samples must have shape (dim, n_samples, ...) with dim >= 2, got {samples.shape}"
            )
        dim = samples.shape[0]
        check_sufficient_size(samples, axis=1, min_size=2)
        check_finite("samples", samples)
        shape = samples.shape[2:]
        tau = np.empty(shape)
        for index in np.ndindex(*shape):
            taus = [
                kendalltau(
                    samples[(i, slice(None), *index)], samples[(j, slice(None), *index)]
                )[0]
                for i, j in combinations(range(dim), 2)
            ]
            # nan for a constant coordinate
            tau[index] = np.mean(taus)
        check_domain(
            "samples",
            tau,
            (tau > 0) & (tau < 1),
            "with a mean Kendall's tau in (0, 1)",
        )
        self._theta = read_only_array(2 * tau / (1 - tau))
        self._dim = dim
        self._set_fitted()
        return self

    @property
    def theta(self) -> NDArray[np.float64]:
        """Parameter, read-only."""
        self._check_fitted()
        return self._theta

    @property
    def shape(self) -> Shape:
        return self.theta.shape

    @property
    def dim(self) -> int:
        self._check_fitted()
        return self._dim

    def _pdf(self, u: Value) -> Density:
        # theta (shape) broadcasts on the right against u (dim, *out)
        theta = self._theta
        s = np.sum(u**-theta, axis=0) - self.dim + 1
        log_c = (
            sum(np.log1p(k * theta) for k in range(self.dim))
            - (1 + theta) * np.sum(np.log(u), axis=0)
            - (self.dim + 1 / theta) * np.log(s)
        )
        return np.exp(log_c)

    def _cdf(self, u: Value) -> Probability:
        # u_i = 0 gives an infinite sum, hence a cdf of 0
        with np.errstate(divide="ignore"):
            s = np.sum(u**-self._theta, axis=0) - self.dim + 1
            return s ** (-1 / self._theta)

    def _sample(self, n: int, shape: Shape, rng: RngLike) -> Value:
        # Marshall-Olkin: V ~ Gamma(1/theta), U_i = (1 + E_i / V)^(-1/theta), E_i ~ Exp(1)
        rng = as_rng(rng)
        v = rng.standard_gamma(
            np.broadcast_to(1 / self._theta, shape), size=(n, *shape)
        )
        e = rng.standard_exponential((self.dim, n, *shape))
        return (1 + e / v) ** (-1 / self._theta)

    @property
    def _kendall_tau(self) -> BroadcastableFloat:
        identity = np.eye(self.dim, dtype=bool).reshape(
            self.dim, self.dim, *[1] * len(self.shape)
        )
        return np.where(identity, 1.0, self._theta / (self._theta + 2))
