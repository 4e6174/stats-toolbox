from functools import wraps

import numpy as np

from stats_toolbox.distribution.core import Distribution
from stats_toolbox.errors import InvalidArgumentError, UnsupportedOperationError
from stats_toolbox.typing import Density, Probability, Value


def support(lower: float = -np.inf, upper: float = np.inf):
    """
    Class decorator: restrict _pdf and _cdf to the closed interval [lower, upper].
    Outside the support, the pdf is 0, and the cdf is 0 below lower and 1 from upper on (so cdf(upper) = 1).
    """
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
    """Check instance attribute isn't None before calling a method"""

    def decorator(method):
        @wraps(method)
        def wrapper(self, *args, **kwargs):
            if getattr(self, attr_name, None) is None:
                raise UnsupportedOperationError(
                    f"{method.__name__.lstrip('_')} is not available for {type(self).__name__}: "
                    "set it with the setter methods before use"
                )
            return method(self, *args, **kwargs)

        return wrapper

    return decorator
