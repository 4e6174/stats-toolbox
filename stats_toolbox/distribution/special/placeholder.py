from collections.abc import Callable
from typing import ClassVar, Literal

import numpy as np
from numpy.typing import NDArray

from stats_toolbox._numpy_engine.checks import check_shapes
from stats_toolbox.distribution.core import Distribution
from stats_toolbox.distribution.utils import check_attr_set
from stats_toolbox.errors import InvalidArgumentError, UnsupportedOperationError
from stats_toolbox.typing import (
    BroadcastableFloat,
    CharacteristicValue,
    Density,
    Frequency,
    Probability,
    Shape,
    Value,
)

METHODS = ("pdf", "cdf", "icdf", "cf")


class PlaceholderDistribution(Distribution):
    """Distribution created empty, whose methods and properties are given by the user.

    Each method is a function of x already broadcast to the output shape, as the private methods of Distribution.
    Created from its shape only, its methods and properties are then set with set_method and set_property.
    Using a method or a property that is not set raises UnsupportedOperationError. Unlike the other distributions,
    it is mutable.

    Args:
        shape (Shape): Shape of the distribution.
    """

    _cls_default_name: ClassVar[str] = "Special Placeholder"

    _methods: dict[str, Callable[[NDArray[np.float64]], NDArray]]
    _mean: NDArray[np.float64] | None
    _var: NDArray[np.float64] | None
    _shape: Shape

    def __init__(self, shape: Shape):
        self._shape = tuple(shape)
        self._methods = {}
        self._mean = None
        self._var = None

    def set_method(
        self,
        method: Literal["pdf", "cdf", "icdf", "cf"],
        func: Callable[[NDArray[np.float64]], NDArray],
    ):
        """Set a method from a function.

        Args:
            method (Literal["pdf", "cdf", "icdf", "cf"]): Method to set.
            func (Callable[[NDArray[np.float64]], NDArray]): Function of x already broadcast to the output shape.
        """
        if method not in METHODS:
            raise InvalidArgumentError(f"Unknown method {method!r}")
        self._methods[method] = func

    def set_property(self, property: Literal["mean", "var"], value: BroadcastableFloat):
        """Set the mean or the variance.

        Args:
            property (Literal["mean", "var"]): Property to set.
            value (BroadcastableFloat): Value, broadcastable to `shape`.
        """
        value = np.asarray(value, dtype=np.float64)
        check_shapes(value.shape, self.shape, mode="broadcast_to")
        match property:
            case "mean":
                self._mean = value
            case "var":
                self._var = value
            case _:
                raise InvalidArgumentError(f"Unknown property {property!r}")

    @property
    def shape(self) -> Shape:
        return self._shape

    @property
    @check_attr_set("_mean")
    def mean(self) -> BroadcastableFloat:
        # Read-only view: copy before modifying
        return np.broadcast_to(self._mean, self.shape)[()]

    @property
    @check_attr_set("_var")
    def var(self) -> BroadcastableFloat:
        # Read-only view: copy before modifying
        return np.broadcast_to(self._var, self.shape)[()]

    def _call(self, method: str, x: NDArray[np.float64]) -> NDArray:
        """Apply the function set for a method, or raise UnsupportedOperationError if it is not set."""
        if method not in self._methods:
            raise UnsupportedOperationError.of(
                method, self, "set it with the setter methods before use"
            )
        return self._methods[method](x)

    def _pdf(self, x: Value) -> Density:
        return self._call("pdf", x)

    def _cdf(self, x: Value) -> Probability:
        return self._call("cdf", x)

    def _icdf(self, x: Probability) -> Value:
        return self._call("icdf", x)

    def _cf(self, t: Frequency) -> CharacteristicValue:
        return self._call("cf", t)
