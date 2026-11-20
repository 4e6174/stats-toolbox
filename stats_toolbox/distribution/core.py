from abc import ABC, abstractmethod
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from stats_toolbox.errors import UnsupportedOperationError
from stats_toolbox.numpy_engine.checks import broadcast_with_shape, check_shapes
from stats_toolbox.typing import (
    BroadcastableFloat,
    CharacteristicValue,
    Density,
    Frequency,
    Probability,
    RngLike,
    Shape,
    Value,
)


def as_rng(rng: RngLike) -> np.random.Generator:
    """Generator from a Generator (returned as is), a seed, or None (fresh entropy).
    A method passing rng to several draws converts it once and passes the Generator on, so that a seed is not
    reused: the draws would be identical. A method forwarding rng to a single draw can pass it as is."""
    return np.random.default_rng(rng)


class Distribution(ABC):
    """Array of independent distributions, of shape `shape`.

    The public methods pdf, cdf, icdf and cf broadcast their argument with `shape` following numpy rules:
    the output shape is np.broadcast_shapes(np.shape(x), shape). Subclasses implement the private methods
    _pdf, _cdf, _icdf and _cf, which receive an argument already broadcast to the output shape.
    """

    @property
    @abstractmethod
    def shape(self) -> Shape: ...

    @property
    @abstractmethod
    def mean(self) -> BroadcastableFloat: ...

    @property
    @abstractmethod
    def var(self) -> BroadcastableFloat: ...

    def pdf(self, x: Value) -> Density:
        return self._evaluate(self._pdf, x)

    def cdf(self, x: Value) -> Probability:
        return self._evaluate(self._cdf, x)

    def icdf(self, x: Probability) -> Value:
        return self._evaluate(self._icdf, x)

    def cf(self, t: Frequency) -> CharacteristicValue:
        """Characteristic function E[exp(itX)]"""
        return self._evaluate(self._cf, t)

    def _evaluate(
        self, method: Callable[[NDArray[np.float64]], NDArray], x: NDArray
    ) -> NDArray | np.generic:
        """Broadcast x with the shape of the distribution, and apply a private method on it.

        The method receives a read-only float64 array of the output shape. Its result is brought back
        to the output shape if it is smaller.
        """
        x = np.asarray(x, dtype=np.float64)
        out = broadcast_with_shape((x.shape, self.shape), ("input", "distrib"))
        res = np.asarray(method(np.broadcast_to(x, out)))
        if res.shape != out or not res.flags.writeable:
            # Copy: the output is a writable array, not a read-only view
            res = np.broadcast_to(res, out).copy()
        # Convert 0-d arrays to numpy scalars
        return res[()]

    @abstractmethod
    def _pdf(self, x: Value) -> Density: ...

    @abstractmethod
    def _cdf(self, x: Value) -> Probability: ...

    @abstractmethod
    def _icdf(self, x: Probability) -> Value: ...

    @abstractmethod
    def _cf(self, t: Frequency) -> CharacteristicValue:
        """Characteristic function, complex128 output"""

    def sample(self, n: int, rng: RngLike = None) -> Value:
        return self.sample_broadcast(n, self.shape, rng)

    def sample_broadcast(self, n: int, shape: Shape, rng: RngLike = None) -> Value:
        # Independent samples in each coordinate of shape, self.shape broadcast to it. Shape (n, *shape)
        check_shapes(self.shape, shape, mode="broadcast_to")
        u = as_rng(rng).uniform(size=(n, *shape))
        try:
            return self.icdf(u)
        except UnsupportedOperationError as error:
            raise UnsupportedOperationError.of(
                "sample", self, "sampling by inversion requires icdf"
            ) from error


def as_grid_points(x: Value, dist: Distribution) -> NDArray:
    """View of x with len(dist.shape) unit axes on the right: each element of x is evaluated on every element of
    dist, for example dist.cf(as_grid_points(grid.t, dist)) has shape (n_grid, *dist.shape)."""
    x = np.asarray(x)
    return x.reshape(x.shape + (1,) * len(dist.shape))
