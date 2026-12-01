from abc import ABC, abstractmethod
from collections.abc import Callable
from functools import wraps

import numpy as np
from numpy.typing import NDArray

from stats_toolbox._numpy_engine.checks import (
    broadcast_with_shape,
    check_shapes,
)
from stats_toolbox._numpy_engine.utils import append_unit_axes
from stats_toolbox.distribution.naming import NamingMixin
from stats_toolbox.distribution.utils import as_rng
from stats_toolbox.errors import InvalidArgumentError, UnsupportedOperationError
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


class Distribution(NamingMixin, ABC):
    """Probability distribution.

    An instance can hold an array of independent distributions of shape `shape`, against which the arguments
    of the methods broadcast following numpy rules. An operation not available raises UnsupportedOperationError.

    Subclasses implement shape, the private properties _mean and _var and the private methods _pdf, _cdf, _icdf and _cf.
    """

    def __repr__(self) -> str:
        return f"{self.name} with shape {self.shape}"

    def _check_ready(self) -> None:
        """Hook called before the public operations, raising if the distribution cannot be used yet."""

    @property
    @abstractmethod
    def shape(self) -> Shape:
        """Shape of the array of distributions."""

    @property
    def mean(self) -> BroadcastableFloat:
        """Mean of the distribution. Shape `shape`, a numpy scalar if `shape` is ()."""
        self._check_ready()
        return self._evaluate_moment(self._mean)

    @property
    def var(self) -> BroadcastableFloat:
        """Variance of the distribution. Shape `shape`, a numpy scalar if `shape` is ()."""
        self._check_ready()
        return self._evaluate_moment(self._var)

    def _evaluate_moment(self, value: BroadcastableFloat) -> NDArray | np.generic:
        """Cast a moment to float64 and broadcast it to the distribution shape."""
        # Read-only view: copy before modifying
        return np.broadcast_to(np.asarray(value, dtype=np.float64), self.shape)[()]

    @property
    @abstractmethod
    def _mean(self) -> BroadcastableFloat:
        """Mean, broadcastable to `shape`."""

    @property
    @abstractmethod
    def _var(self) -> BroadcastableFloat:
        """Variance, broadcastable to `shape`."""

    def pdf(self, x: Value) -> Density:
        """Probability density function.

        Args:
            x (Value): Points.

        Returns:
            Density: Density at x.
        """
        return self._evaluate_method(self._pdf, x)

    def cdf(self, x: Value) -> Probability:
        """Cumulative distribution function P(X <= x).

        Args:
            x (Value): Points.

        Returns:
            Probability: Cdf at x.
        """
        return self._evaluate_method(self._cdf, x)

    def icdf(self, x: Probability) -> Value:
        """Inverse cumulative distribution function (quantile function).

        Args:
            x (Probability): Probabilities in [0, 1].

        Returns:
            Value: Quantiles of level x.
        """
        return self._evaluate_method(self._icdf, x)

    def cf(self, t: Frequency) -> CharacteristicValue:
        """Characteristic function E[exp(itX)].

        Args:
            t (Frequency): Frequencies.

        Returns:
            CharacteristicValue: Complex values at t.
        """
        return self._evaluate_method(self._cf, t)

    def _evaluate_method(
        self, method: Callable[[NDArray[np.float64]], NDArray], x: NDArray
    ) -> NDArray | np.generic:
        """Broadcast x against the distribution shape, apply a private method on it and return a writable result."""
        self._check_ready()
        x = np.asarray(x, dtype=np.float64)
        out = broadcast_with_shape((x.shape, self.shape), ("input", "distrib"))
        res = np.asarray(method(np.broadcast_to(x, out)))
        if res.shape != out or not res.flags.writeable:
            # Copy: the output is a writable array, not a read-only view
            res = np.broadcast_to(res, out).copy()
        # Convert 0-d arrays to numpy scalars
        return res[()]

    @abstractmethod
    def _pdf(self, x: Value) -> Density:
        """Density at x, already broadcast to the output shape."""

    @abstractmethod
    def _cdf(self, x: Value) -> Probability:
        """Cdf at x, already broadcast to the output shape."""

    @abstractmethod
    def _icdf(self, x: Probability) -> Value:
        """Quantiles at x, already broadcast to the output shape."""

    @abstractmethod
    def _cf(self, t: Frequency) -> CharacteristicValue:
        """Characteristic function at t, already broadcast to the output shape. Complex128 output."""

    def sample(self, n: int, rng: RngLike = None) -> Value:
        """Draw independent samples.

        Args:
            n (int): Number of samples.
            rng (RngLike): Generator, seed, or None for fresh entropy.

        Returns:
            Value: Samples, along a new first axis of size n.
        """
        self._check_ready()
        return self.sample_broadcast(n, self.shape, rng)

    def sample_broadcast(self, n: int, shape: Shape, rng: RngLike = None) -> Value:
        """Draw independent samples on a shape larger than the distribution, each element getting its own draws.

        Args:
            n (int): Number of samples.
            shape (Shape): Target shape, `shape` of the distribution being broadcastable to it.
            rng (RngLike): Generator, seed, or None for fresh entropy.

        Returns:
            Value: Samples. Shape (n, *shape).
        """
        self._check_ready()
        check_shapes(self.shape, shape, mode="broadcast_to")
        u = as_rng(rng).uniform(size=(n, *shape))
        try:
            return self.icdf(u)
        except UnsupportedOperationError as error:
            raise UnsupportedOperationError.of(
                "sample", self, "sampling by inversion requires icdf"
            ) from error


def support(lower: float = -np.inf, upper: float = np.inf):
    """Class decorator restricting _pdf and _cdf to [lower, upper]: outside, the pdf is 0 and the cdf 0 or 1."""
    if not lower < upper:
        raise InvalidArgumentError(
            f"The support needs lower < upper, got [{lower}, {upper}]"
        )

    def restrict_pdf(method):
        @wraps(method)
        def wrapper(self: Distribution, x: Value) -> Density:
            # x is already broadcast to the output shape by Distribution._evaluate_method
            inside = method(self, np.clip(x, lower, upper))
            return np.where((x < lower) | (x > upper), 0.0, inside)

        return wrapper

    def restrict_cdf(method):
        @wraps(method)
        def wrapper(self: Distribution, x: Value) -> Probability:
            inside = method(self, np.clip(x, lower, upper))
            return np.where(x < lower, 0.0, np.where(x >= upper, 1.0, inside))

        return wrapper

    def decorate(cls):
        for name, restrict in (("_pdf", restrict_pdf), ("_cdf", restrict_cdf)):
            # An inherited method may already be restricted
            if name not in cls.__dict__:
                raise TypeError(f"{cls.__name__} must define {name} itself")
            setattr(cls, name, restrict(cls.__dict__[name]))
        return cls

    return decorate


def as_grid_points(x: Value, dist: Distribution) -> NDArray:
    """Reshape x so that each of its points is evaluated on every element of dist.

    Args:
        x (Value): Points, of any shape.
        dist (Distribution): Distribution to evaluate.

    Returns:
        NDArray: View of x with len(dist.shape) unit axes on the right. For example,
            dist.cf(as_grid_points(t, dist)) has shape (*t.shape, *dist.shape).
    """
    return append_unit_axes(np.asarray(x), len(dist.shape))
