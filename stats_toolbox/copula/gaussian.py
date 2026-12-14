from typing import ClassVar, Self

import numpy as np
from numpy.typing import NDArray
from scipy.special import ndtr, ndtri
from scipy.stats import multivariate_normal

from stats_toolbox._mixins import FitMixin
from stats_toolbox._numpy_engine.checks import check_sufficient_size
from stats_toolbox.copula.core import Copula
from stats_toolbox.errors import (
    InvalidArgumentError,
    ShapeError,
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

# Scores are clipped to +-_SCORE_LIMIT in the cdf, and the generator of its algorithm is seeded with _SEED
_SCORE_LIMIT = 10.0
_SEED = 0


class GaussianCopula(FitMixin, Copula):
    """Gaussian copula of correlation matrix `corr`, of shape (dim, dim, *shape).

    The cdf has no closed form: it is the cdf of the multivariate normal law at Phi^-1(u), computed by
    scipy.stats.multivariate_normal.cdf (a quasi-Monte-Carlo algorithm), with a fixed seed so that two calls agree.
    Its accuracy is the one of scipy, of the order of 1e-5 by default, and it is slow in dimension 3 and more. scipy
    takes one correlation matrix, so the cdf loops over the elements of a batch in Python: it is slower for a large
    batch.

    Math:
        c(u) = |R|^(-1/2) exp(-1/2 z^T (R^-1 - I) z), with z_i = Phi^-1(u_i)
        C(u) = P(Z_1 <= z_1, ..., Z_d <= z_d), with Z normal of correlation R
        tau_ij = 2 / pi arcsin(R_ij)

    Args:
        corr (BroadcastableFloat | None): Correlation matrices, shape (dim, dim, *shape): symmetric, with a unit
            diagonal, and positive definite. If omitted, the copula is not fitted: call fit before use.
    """

    _cls_default_name: ClassVar[str] = "GaussianCopula"

    def __init__(self, corr: BroadcastableFloat | None = None) -> None:
        if corr is None:
            return
        self._set_state(corr)
        self._set_fitted()

    def fit(self, samples: Value) -> Self:
        """Fit by the correlation of the normal scores: the correlation matrix is the empirical correlation of
        Phi^-1(samples).

        This is the usual approximation of the maximum likelihood estimator, not the estimator itself: the exact
        maximum likelihood would also have to enforce the unit diagonal while maximizing the likelihood of the
        copula, which has no closed form, and no numerical optimization is done here.

        The samples are on the scale of the copula: give pseudo-observations, see pseudo_observations, when the
        marginals are unknown. The dimension of the copula is taken from the samples.

        Args:
            samples (Value): Observations in the open interval (0, 1), at least dim + 1 of them and not constant.
                Shape (dim, n_samples, *shape).

        Returns:
            Self: The fitted copula.
        """
        samples = read_only_array(samples)
        if samples.ndim < 2 or samples.shape[0] < 2:
            raise ShapeError(
                f"samples must have shape (dim, n_samples, ...) with dim >= 2, got {samples.shape}"
            )
        dim = samples.shape[0]
        check_sufficient_size(samples, axis=1, min_size=dim + 1)
        check_finite("samples", samples)
        check_domain(
            "samples",
            samples,
            (samples > 0) & (samples < 1),
            "in the open interval (0, 1)",
        )
        scores = ndtri(samples)
        scores = scores - scores.mean(axis=1, keepdims=True)
        cov = np.einsum("in...,jn...->ij...", scores, scores)
        std = np.sqrt(np.einsum("ii...->i...", cov))
        check_domain(
            "samples",
            samples,
            np.all(std > 0, axis=0),
            "not constant along the observations",
        )
        self._set_state(cov / (std[:, None] * std[None, :]))
        self._set_fitted()
        return self

    def _set_state(self, corr: BroadcastableFloat) -> None:
        """Validate corr and assign it, with its derived quantities, only if it is valid."""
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
        self._check_fitted()
        return self._corr

    @property
    def shape(self) -> Shape:
        return self.corr.shape[2:]

    @property
    def dim(self) -> int:
        self._check_fitted()
        return self._dim

    def _pdf(self, u: Value) -> Density:
        z = ndtri(u)
        # Identity, with unit axes to broadcast against the batch axes
        identity = np.eye(self.dim).reshape(self.dim, self.dim, *[1] * len(self.shape))
        quad = np.einsum("i...,ij...,j...->...", z, self._inv - identity, z)
        return np.exp(-0.5 * (self._logdet + quad))

    def _cdf(self, u: Value) -> Probability:
        out = u.shape[1:]
        if 0 in out:
            return np.empty(out)
        # The scores of 0 and 1 are infinite: the clip keeps scipy away from infinities, at a cost of the order of
        # Phi(-_SCORE_LIMIT) on the cdf, far below the accuracy of the algorithm
        z = np.clip(ndtri(u), -_SCORE_LIMIT, _SCORE_LIMIT)
        values = np.empty(out)
        # scipy takes one correlation matrix: loop over the elements of the batch, which are the last axes of out.
        # An axis of size 1 of the copula is broadcast against a larger axis of out, hence the index 0
        n_batch = len(self.shape)
        for index in np.ndindex(*out[len(out) - n_batch :]):
            corr_index = tuple(
                0 if size == 1 else i for i, size in zip(index, self.shape)
            )
            # Fixed generator: the quasi-Monte-Carlo algorithm of scipy is random, and two calls must agree
            values[(..., *index)] = multivariate_normal.cdf(
                np.moveaxis(z[(slice(None), ..., *index)], 0, -1),
                cov=self._corr[(slice(None), slice(None), *corr_index)],
                rng=_SEED,
            )
        lower = np.maximum(u.sum(axis=0) - self.dim + 1.0, 0.0)
        upper = u.min(axis=0)
        # A coordinate at 0 gives exactly 0, the clip removes the errors of the algorithm outside the Frechet
        # bounds
        return np.where(np.any(u <= 0.0, axis=0), 0.0, np.clip(values, lower, upper))

    def _sample(self, n: int, shape: Shape, rng: RngLike) -> Value:
        eps = as_rng(rng).standard_normal((self.dim, n, *shape))
        # chol (dim, dim, *self.shape) against eps (dim, n, *shape): the batch axes broadcast on the right
        z = np.einsum("ij...,j...->i...", self._chol, eps)
        return ndtr(z)

    @property
    def _kendall_tau(self) -> BroadcastableFloat:
        # The clip guards against a diagonal off by rounding
        return 2.0 / np.pi * np.arcsin(np.clip(self._corr, -1.0, 1.0))
