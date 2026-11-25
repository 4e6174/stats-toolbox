"""Helpers to implement distributions, shared by stats_toolbox.distribution and stats_toolbox.transforms: random
generators, attribute and domain checks, read-only arrays."""

from functools import wraps

import numpy as np
from numpy.typing import NDArray

from stats_toolbox.errors import InvalidArgumentError, UnsupportedOperationError
from stats_toolbox.typing import RngLike


def as_rng(rng: RngLike) -> np.random.Generator:
    """Convert rng to a Generator. Convert it once before several draws, so that a seed is not reused."""
    return np.random.default_rng(rng)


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
