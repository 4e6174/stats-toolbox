from typing import ClassVar

import numpy as np
from numpy.typing import NDArray

from stats_toolbox.copula.core import Copula, check_dim
from stats_toolbox.typing import (
    BroadcastableFloat,
    Density,
    Probability,
    RngLike,
    Shape,
    Value,
)
from stats_toolbox.utils import as_rng, check_positive, read_only_array


class ClaytonCopula(Copula):
    """Clayton copula of parameter theta > 0, which models a dependence in the lower tail.

    Math:
        C(u) = S^(-1/theta), with S = sum_i u_i^(-theta) - d + 1
        c(u) = prod_{k=0}^{d-1} (1 + k theta) prod_i u_i^(-(1 + theta)) S^(-(d + 1/theta))
        tau_ij = theta / (theta + 2)
    """

    _cls_default_name: ClassVar[str] = "ClaytonCopula"

    def __init__(self, theta: BroadcastableFloat, dim: int) -> None:
        """
        Args:
            theta (BroadcastableFloat): Parameter, strictly positive. Its shape is the shape of the copula.
            dim (int): Dimension, an integer at least 2.
        """
        theta = read_only_array(theta)
        check_positive("theta", theta)
        self._theta = theta
        self._dim = check_dim(dim)

    @property
    def theta(self) -> NDArray[np.float64]:
        """Parameter, read-only."""
        return self._theta

    @property
    def shape(self) -> Shape:
        return self._theta.shape

    @property
    def dim(self) -> int:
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
