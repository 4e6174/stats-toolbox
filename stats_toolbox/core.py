from abc import ABC, abstractmethod
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from stats_toolbox.numpy_engine.checks import broadcast_with_shape
from stats_toolbox.typing import (
    BroadcastableFloat,
    CharacteristicValue,
    Density,
    Frequency,
    Probability,
    Shape,
    Value,
)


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
        self, method: Callable[[NDArray[np.float64]], NDArray], x: Value
    ) -> NDArray | np.generic:
        """Broadcast x with the shape of the distribution, and apply a private method on it.

        The method receives a read-only float64 array of the output shape. Its result is brought back
        to the output shape if it is smaller.
        """
        x = np.asarray(x, dtype=np.float64)
        out = broadcast_with_shape(x.shape, self.shape)
        res = np.asarray(method(np.broadcast_to(x, out)))
        if res.shape != out or not res.flags.writeable:
            # Copy: the output is a writable array, not a read-only view
            res = np.broadcast_to(res, out).copy()
        # Convert 0-d arrays to numpy scalars
        return res[()]

    @abstractmethod
    def _pdf(self, x: NDArray[np.float64]) -> NDArray: ...

    @abstractmethod
    def _cdf(self, x: NDArray[np.float64]) -> NDArray: ...

    @abstractmethod
    def _icdf(self, x: NDArray[np.float64]) -> NDArray: ...

    @abstractmethod
    def _cf(self, t: NDArray[np.float64]) -> NDArray:
        """Characteristic function, complex128 output"""

    def sample(self, n: int) -> Value:
        """Independent samples of each element, by inverse transform. Shape (n, *shape)"""
        size = (n, *self.shape)
        u = np.random.uniform(size=size)
        return self.icdf(u)
