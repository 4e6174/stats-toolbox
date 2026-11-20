"""Helpers to implement distributions, shared by stats_toolbox.distribution and stats_toolbox.transforms: support
restriction, attribute and domain checks, read-only arrays."""

from functools import wraps

import numpy as np
from numpy.typing import NDArray

from stats_toolbox.distribution.core import Distribution
from stats_toolbox.errors import InvalidArgumentError, UnsupportedOperationError
from stats_toolbox.typing import Density, Probability, Value


def support(lower: float = -np.inf, upper: float = np.inf):
    """Class decorator restricting _pdf and _cdf to [lower, upper]: outside, the pdf is 0 and the cdf 0 or 1."""
    if not lower < upper:
        raise InvalidArgumentError(
            f"The support needs lower < upper, got [{lower}, {upper}]"
        )

    def restrict_pdf(method):
        @wraps(method)
        def wrapper(self: Distribution, x: Value) -> Density:
            # x is already broadcast to the output shape by Distribution._evaluate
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


def check_attr_set(attr_name):
    """Method decorator raising UnsupportedOperationError if an attribute is None."""

    def decorator(method):
        @wraps(method)
        def wrapper(self, *args, **kwargs):
            if getattr(self, attr_name, None) is None:
                raise UnsupportedOperationError.of(
                    method.__name__.lstrip("_"),
                    self,
                    "set it with the setter methods before use",
                )
            return method(self, *args, **kwargs)

        return wrapper

    return decorator


def check_domain(
    name: str, value: NDArray, valid: NDArray[np.bool_], requirement: str
) -> None:
    """Raise InvalidArgumentError if valid is False somewhere, naming the first invalid element."""
    if not np.all(valid):
        index = (
            tuple(np.argwhere(~np.asarray(valid))[0].tolist()) if np.ndim(valid) else ()
        )
        where = f" at index {index}" if index else ""
        raise InvalidArgumentError(
            f"{name} must be {requirement}, got {np.asarray(value)[index]}{where}"
        )


def check_finite(name: str, value: NDArray) -> None:
    """Check that an argument has no NaN or infinite element."""
    check_domain(name, value, np.isfinite(value), "finite")


def check_positive(name: str, value: NDArray) -> None:
    """Check that an argument is finite and strictly positive."""
    check_finite(name, value)
    check_domain(name, value, value > 0, "strictly positive")


def read_only_array(value, dtype=np.float64) -> NDArray:
    """Read-only array copy of value."""
    array = np.array(value, dtype=dtype)
    array.flags.writeable = False
    return array
