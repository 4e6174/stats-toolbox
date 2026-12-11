from typing import ClassVar

import numpy as np
from numpy.typing import NDArray
from scipy.special import ndtr, ndtri

from stats_toolbox.copula.core import Copula
from stats_toolbox.errors import (
    InvalidArgumentError,
    ShapeError,
    UnsupportedOperationError,
)
from stats_toolbox.typing import (
    BroadcastableFloat,
    Density,
    Probability,
    RngLike,
    Shape,
    Value,
)
from stats_toolbox.utils import as_rng, check_domain, check_finite, read_only_array

_TOLERANCE = 1e-12


class GaussianCopula(Copula):
    """Gaussian copula of correlation matrix `corr`, of shape (dim, dim, *shape).

    The cdf has no closed form: it raises UnsupportedOperationError.

    Math:
        c(u) = |R|^(-1/2) exp(-1/2 z^T (R^-1 - I) z), with z_i = Phi^-1(u_i)
        tau_ij = 2 / pi arcsin(R_ij)
    """

    _cls_default_name: ClassVar[str] = "GaussianCopula"

    def __init__(self, corr: BroadcastableFloat) -> None:
        """
        Args:
            corr (BroadcastableFloat): Correlation matrices, shape (dim, dim, *shape): symmetric, with a unit
                diagonal, and positive definite.
        """
        corr = read_only_array(corr)
        if corr.ndim < 2 or corr.shape[0] != corr.shape[1] or corr.shape[0] < 2:
            raise ShapeError(
                f"corr must have shape (dim, dim, ...) with dim >= 2, got {corr.shape}"
            )
        dim = corr.shape[0]
        check_finite("corr", corr)
        # Batch axes last, as numpy.linalg expects: (*shape, dim, dim)
        matrices = np.moveaxis(corr, (0, 1), (-2, -1))
        check_domain(
            "corr",
            corr,
            np.abs(matrices - np.swapaxes(matrices, -1, -2)).max(axis=(-2, -1))
            <= _TOLERANCE,
            "symmetric",
        )
        check_domain(
            "corr",
            corr,
            np.abs(np.diagonal(matrices, axis1=-2, axis2=-1) - 1.0).max(axis=-1)
            <= _TOLERANCE,
            "with a unit diagonal",
        )
        try:
            chol = np.linalg.cholesky(matrices)
        except np.linalg.LinAlgError as error:
            raise InvalidArgumentError("corr must be positive definite") from error
        self._corr = corr
        self._dim = dim
        self._chol = np.moveaxis(chol, (-2, -1), (0, 1))
        self._inv = np.moveaxis(np.linalg.inv(matrices), (-2, -1), (0, 1))
        self._logdet = np.linalg.slogdet(matrices)[1]

    @property
    def corr(self) -> NDArray[np.float64]:
        """Correlation matrices, shape (dim, dim, *shape), read-only."""
        return self._corr

    @property
    def shape(self) -> Shape:
        return self._corr.shape[2:]

    @property
    def dim(self) -> int:
        return self._dim

    def _pdf(self, u: Value) -> Density:
        z = ndtri(u)
        # Identity, with unit axes to broadcast against the batch axes
        identity = np.eye(self.dim).reshape(self.dim, self.dim, *[1] * len(self.shape))
        quad = np.einsum("i...,ij...,j...->...", z, self._inv - identity, z)
        return np.exp(-0.5 * (self._logdet + quad))

    def _cdf(self, u: Value) -> Probability:
        raise UnsupportedOperationError.of(
            "cdf", self, "no closed form for the multivariate normal cdf"
        )

    def _sample(self, n: int, shape: Shape, rng: RngLike) -> Value:
        eps = as_rng(rng).standard_normal((self.dim, n, *shape))
        # chol (dim, dim, *self.shape) against eps (dim, n, *shape): the batch axes broadcast on the right
        z = np.einsum("ij...,j...->i...", self._chol, eps)
        return ndtr(z)

    @property
    def _kendall_tau(self) -> BroadcastableFloat:
        # The clip guards against a diagonal off by rounding
        return 2.0 / np.pi * np.arcsin(np.clip(self._corr, -1.0, 1.0))
