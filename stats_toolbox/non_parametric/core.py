from functools import wraps
from typing import Literal

import numpy as np

from stats_toolbox.core import Distribution
from stats_toolbox.numpy_engine.checks import check_shapes
from stats_toolbox.numpy_engine.linear_interpolation import LinearInterpolator
from stats_toolbox.typing import BroadcastableFloat, Density, Probability, Shape, Value


def check_attr_set(attr_name):
    """Vérifie que les attributs de l'instance sont non None avant d'appeler la méthode."""

    def decorator(method):
        @wraps(method)
        def wrapper(self, *args, **kwargs):
            if getattr(self, attr_name, None) is None:
                raise NotImplementedError(
                    "Method or property is not set. Please set with setter methods before use."
                )
            return method(self, *args, **kwargs)

        return wrapper

    return decorator


class LinearApproxDistribution(Distribution):
    pdf_approx: LinearInterpolator | None
    cdf_approx: LinearInterpolator | None
    icdf_approx: LinearInterpolator | None
    _mean: BroadcastableFloat | None
    _var: BroadcastableFloat | None
    _shape: Shape | None

    def __init__(self, shape: Shape):
        self._shape = shape
        self.pdf_approx = None
        self.cdf_approx = None
        self.icdf_approx = None
        self._mean = None
        self._var = None

    def set_property(self, property: Literal["mean", "var"], value: BroadcastableFloat):
        check_shapes(np.shape(value), self.shape, mode="broadcast_to")
        match property:
            case "mean":
                self._mean = value
            case "var":
                self._var = value

    def set_method(
        self,
        method: Literal["pdf", "cdf", "icdf"],
        x_grid: Value | Probability,
        y_grid: Value | Density | Probability,
    ):
        check_shapes(np.asarray(y_grid).shape[1:], self.shape, mode="strict")

        match method:
            case "pdf":
                self.pdf_approx = LinearInterpolator(x_grid, y_grid)
            case "cdf":
                self.cdf_approx = LinearInterpolator(x_grid, y_grid)
            case "icdf":
                self.icdf_approx = LinearInterpolator(x_grid, y_grid)

    @property
    def shape(self) -> Shape:
        return self._shape

    @property
    @check_attr_set("_mean")
    def mean(self) -> BroadcastableFloat:
        return self._mean

    @property
    @check_attr_set("_var")
    def var(self) -> BroadcastableFloat:
        return self._var

    @check_attr_set("pdf_approx")
    def pdf(self, x: Value) -> Density:
        return self.pdf_approx(x, outside="fill", fill_value=0)

    @check_attr_set("cdf_approx")
    def cdf(self, x: Value) -> Probability:
        return np.clip(self.cdf_approx(x, outside="extrapolate"), 0, 1)

    @check_attr_set("icdf_approx")
    def icdf(self, x: Probability) -> Value:
        return self.icdf_approx(x, outside="extrapolate")


class KDEDistribution(Distribution): ...
