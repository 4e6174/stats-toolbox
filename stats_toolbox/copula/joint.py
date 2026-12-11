from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from stats_toolbox._mixins import NamingMixin
from stats_toolbox._numpy_engine.checks import broadcast_with_shape
from stats_toolbox.copula.core import Copula, broadcast_points
from stats_toolbox.distribution.core import Distribution
from stats_toolbox.errors import InvalidArgumentError, UnsupportedOperationError
from stats_toolbox.typing import Density, Probability, RngLike, Shape, Value
from stats_toolbox.utils import read_only_array


class JointDistribution(NamingMixin):
    """Joint distribution of dependent variables, built from a copula and one marginal distribution per coordinate.

    It is not a Distribution: points have shape (dim, *rest), with the axis of the dimension first, like for a copula.
    rest broadcasts with `shape`, the broadcast shape of the copula and of the marginals, and the output has the
    shape broadcast(rest, shape). Samples have shape (dim, n, *shape).

    Math:
        F(x) = C(F_1(x_1), ..., F_d(x_d))
        f(x) = c(F_1(x_1), ..., F_d(x_d)) prod_i f_i(x_i)
    """

    def __init__(self, copula: Copula, marginals: Sequence[Distribution]) -> None:
        """
        Args:
            copula (Copula): Dependence between the coordinates.
            marginals (Sequence[Distribution]): One distribution per coordinate, `copula.dim` of them.
        """
        if len(marginals) != copula.dim:
            raise InvalidArgumentError(
                f"Expected {copula.dim} marginals for a copula of dim {copula.dim}, got {len(marginals)}"
            )
        self._copula = copula
        self._marginals = tuple(marginals)
        self._shape = broadcast_with_shape(
            [copula.shape, *(m.shape for m in marginals)],
            ["copula", *(m.name for m in marginals)],
        )

    @property
    def default_name(self) -> str:
        return f"Joint {self._copula.name}"

    def __repr__(self) -> str:
        return f"{self.name} of dim {self.dim} with shape {self.shape}"

    @property
    def copula(self) -> Copula:
        """Copula of the joint distribution."""
        return self._copula

    @property
    def marginals(self) -> tuple[Distribution, ...]:
        """Marginal distributions, one per coordinate."""
        return self._marginals

    @property
    def dim(self) -> int:
        """Number of coordinates."""
        return self._copula.dim

    @property
    def shape(self) -> Shape:
        """Broadcast shape of the copula and of the marginals."""
        return self._shape

    def pdf(self, x: Value) -> Density:
        """Joint density.

        Args:
            x (Value): Points. Shape (dim, *rest), rest broadcasting with `shape`.

        Returns:
            Density: Density at x. Shape broadcast(rest, shape), a numpy scalar if it is ().
        """
        points, _ = broadcast_points(x, self.dim, self.shape, "joint distribution")
        u = np.stack([m.cdf(points[i]) for i, m in enumerate(self._marginals)])
        marginal_pdf = np.stack(
            [m.pdf(points[i]) for i, m in enumerate(self._marginals)]
        )
        return (self._copula.pdf(u) * np.prod(marginal_pdf, axis=0))[()]

    def cdf(self, x: Value) -> Probability:
        """Joint cumulative distribution function, available if the copula has a cdf.

        Args:
            x (Value): Points. Shape (dim, *rest), rest broadcasting with `shape`.

        Returns:
            Probability: Cdf at x. Shape broadcast(rest, shape), a numpy scalar if it is ().
        """
        points, _ = broadcast_points(x, self.dim, self.shape, "joint distribution")
        u = np.stack([m.cdf(points[i]) for i, m in enumerate(self._marginals)])
        return self._copula.cdf(u)

    def sample(self, n: int, rng: RngLike = None) -> NDArray:
        """Draw independent samples, by inversion of the marginals applied to samples of the copula.

        Args:
            n (int): Number of samples.
            rng (RngLike): Generator, seed, or None for fresh entropy.

        Returns:
            NDArray: Samples. Shape (dim, n, *shape).
        """
        u = self._copula.sample_broadcast(n, self.shape, rng)
        try:
            return np.stack([m.icdf(u[i]) for i, m in enumerate(self._marginals)])
        except UnsupportedOperationError as error:
            raise UnsupportedOperationError.of(
                "sample",
                self,
                "sampling requires the icdf of every marginal, see relax",
            ) from error

    @property
    def mean(self) -> NDArray[np.float64]:
        """Means of the marginals. Shape (dim, *shape), read-only."""
        return self._stack_moments([m.mean for m in self._marginals])

    @property
    def var(self) -> NDArray[np.float64]:
        """Variances of the marginals. Shape (dim, *shape), read-only."""
        return self._stack_moments([m.var for m in self._marginals])

    def _stack_moments(self, moments: list) -> NDArray[np.float64]:
        return read_only_array(
            np.stack([np.broadcast_to(m, self.shape) for m in moments])
        )
