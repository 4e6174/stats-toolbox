from abc import ABC, abstractmethod
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from stats_toolbox._mixins import NamingMixin
from stats_toolbox._numpy_engine.checks import broadcast_with_shape, check_shapes
from stats_toolbox.errors import InvalidArgumentError, ShapeError
from stats_toolbox.typing import (
    BroadcastableFloat,
    Density,
    Probability,
    RngLike,
    Shape,
    Value,
)
from stats_toolbox.utils import as_rng, read_only_array


def check_dim(dim: int) -> int:
    """Check that dim is an integer at least 2, and return it as an int."""
    if isinstance(dim, bool) or not isinstance(dim, (int, np.integer)) or dim < 2:
        raise InvalidArgumentError(f"dim must be an integer >= 2, got {dim!r}")
    return int(dim)


def broadcast_points(
    u: Value, dim: int, shape: Shape, label: str
) -> tuple[NDArray[np.float64], Shape]:
    """Check points of shape (dim, *rest) against an object of shape `shape`, and broadcast them.

    Args:
        u (Value): Points, with the axis of the dimension first.
        dim (int): Expected size of the axis 0.
        shape (Shape): Shape of the object, rest broadcasting with it.
        label (str): Name of the object in the error messages.

    Returns:
        tuple[NDArray[np.float64], Shape]: Read-only view of the points broadcast to (dim, *out), and the output
            shape out = broadcast(rest, shape).

    Raises:
        ShapeError: If u has no axis 0 or its size is not dim.
        BroadcastError: If rest is not compatible with shape.
    """
    u = np.asarray(u, dtype=np.float64)
    if u.ndim == 0 or u.shape[0] != dim:
        raise ShapeError(
            f"Points must have shape ({dim}, ...) for a {label} of dim {dim}, got {u.shape}"
        )
    out = broadcast_with_shape((u.shape[1:], shape), ("input", label))
    # Only the axes after the axis 0 broadcast on the right: add the missing unit axes right after it
    u = u.reshape(dim, *[1] * (len(out) - u.ndim + 1), *u.shape[1:])
    return np.broadcast_to(u, (dim, *out)), out


class Copula(NamingMixin, ABC):
    """Copula of dimension `dim`: joint distribution on [0, 1]^dim with uniform margins.

    An instance can hold an array of independent copulas of shape `shape`, against which the points broadcast
    following numpy rules. The axis of the dimension is always the axis 0, on the left, and the batch is aligned
    on the right: a point u has shape (dim, *rest), where rest broadcasts with `shape`, so that u[i] can be passed
    as is to the cdf or icdf of the i-th marginal. An operation not available raises UnsupportedOperationError.

    The pdf is 0 as soon as a coordinate is outside the open interval (0, 1), and the cdf is evaluated on the
    coordinates clipped to [0, 1].

    Subclasses implement shape, dim and the private methods _pdf, _cdf, _sample and _kendall_tau.
    """

    def __repr__(self) -> str:
        return f"{self.name} of dim {self.dim} with shape {self.shape}"

    def _check_ready(self) -> None:
        """Hook called before the public operations, raising if the copula cannot be used yet."""

    @property
    @abstractmethod
    def shape(self) -> Shape:
        """Shape of the array of copulas."""

    @property
    @abstractmethod
    def dim(self) -> int:
        """Dimension of the copula, at least 2."""

    def pdf(self, u: Value) -> Density:
        """Density of the copula, 0 outside of the open cube (0, 1)^dim.

        Args:
            u (Value): Points. Shape (dim, *rest), rest broadcasting with `shape`.

        Returns:
            Density: Density at u. Shape broadcast(rest, shape), a numpy scalar if it is ().
        """
        return self._evaluate_method(self._pdf_on_cube, u)

    def cdf(self, u: Value) -> Probability:
        """Cumulative distribution function P(U_1 <= u_1, ..., U_d <= u_d), evaluated on u clipped to [0, 1].

        Args:
            u (Value): Points. Shape (dim, *rest), rest broadcasting with `shape`.

        Returns:
            Probability: Cdf at u. Shape broadcast(rest, shape), a numpy scalar if it is ().
        """
        return self._evaluate_method(self._cdf_on_cube, u)

    def _pdf_on_cube(self, u: Value) -> Density:
        # _pdf only sees the interior: outside points are moved to the centre and their result discarded
        inside = np.all((u > 0.0) & (u < 1.0), axis=0)
        values = self._pdf(np.where(inside, u, 0.5))
        return np.where(inside, values, 0.0)

    def _cdf_on_cube(self, u: Value) -> Probability:
        return self._cdf(np.clip(u, 0.0, 1.0))

    def _evaluate_method(
        self, method: Callable[[NDArray[np.float64]], NDArray], u: Value
    ) -> NDArray | np.generic:
        """Check and broadcast u against the copula shape, apply a method on it and return a writable result."""
        self._check_ready()
        u, out = broadcast_points(u, self.dim, self.shape, "copula")
        res = np.asarray(method(u))
        if res.shape != out or not res.flags.writeable:
            # Copy: the output is a writable array, not a read-only view
            res = np.broadcast_to(res, out).copy()
        # Convert 0-d arrays to numpy scalars
        return res[()]

    @abstractmethod
    def _pdf(self, u: Value) -> Density:
        """Density at u, broadcast to (dim, *out) and inside (0, 1)^dim. Returns shape out."""

    @abstractmethod
    def _cdf(self, u: Value) -> Probability:
        """Cdf at u, broadcast to (dim, *out) and inside [0, 1]^dim. Returns shape out.

        Raises UnsupportedOperationError if there is no closed form.
        """

    def sample(self, n: int, rng: RngLike = None) -> Value:
        """Draw independent samples.

        Args:
            n (int): Number of samples.
            rng (RngLike): Generator, seed, or None for fresh entropy.

        Returns:
            Value: Samples in (0, 1). Shape (dim, n, *shape).
        """
        self._check_ready()
        return self.sample_broadcast(n, self.shape, rng)

    def sample_broadcast(self, n: int, shape: Shape, rng: RngLike = None) -> Value:
        """Draw independent samples on a shape larger than the copula, each element getting its own draws.

        Args:
            n (int): Number of samples.
            shape (Shape): Target shape, `shape` of the copula being broadcastable to it.
            rng (RngLike): Generator, seed, or None for fresh entropy.

        Returns:
            Value: Samples in (0, 1). Shape (dim, n, *shape).
        """
        self._check_ready()
        check_shapes(self.shape, shape, mode="broadcast_to")
        return self._sample(n, shape, as_rng(rng))

    @abstractmethod
    def _sample(self, n: int, shape: Shape, rng: RngLike) -> Value:
        """Samples of shape (dim, n, *shape), `shape` being already checked.

        rng is already a Generator when called by sample_broadcast: implementations still convert it with as_rng,
        which returns a Generator unchanged.
        """

    @property
    def kendall_tau(self) -> NDArray:
        """Kendall's tau of each pair of coordinates. Shape (dim, dim, *shape), 1 on the diagonal, read-only."""
        self._check_ready()
        tau = np.asarray(self._kendall_tau, dtype=np.float64)
        return read_only_array(
            np.broadcast_to(tau, (self.dim, self.dim, *self.shape)).copy()
        )

    @property
    @abstractmethod
    def _kendall_tau(self) -> BroadcastableFloat:
        """Kendall's tau, broadcastable to (dim, dim, *shape)."""
