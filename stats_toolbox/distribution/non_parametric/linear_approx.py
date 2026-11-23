from typing import Literal

import numpy as np
from numpy.typing import NDArray

from stats_toolbox._numpy_engine.checks import (
    check_shapes,
)
from stats_toolbox._numpy_engine.linear_interpolation import LinearInterpolator
from stats_toolbox.distribution.core import Distribution
from stats_toolbox.distribution.utils import check_attr_set
from stats_toolbox.errors import InvalidArgumentError
from stats_toolbox.typing import (
    BroadcastableFloat,
    CharacteristicValue,
    Density,
    Frequency,
    Probability,
    Shape,
    Value,
)


class LinearApproxDistribution(Distribution):
    """Distribution whose methods are piecewise linear approximations on grids.

    Created empty, its methods and properties are then set with set_method and set_property. Using one that
    is not set raises UnsupportedOperationError. Outside their grid, pdf and cf are 0, cdf and icdf are
    extrapolated.

    It is also the result of stats_toolbox.convolution.convolve, which sets pdf, cdf and cf, and mean and var when
    all its inputs provide them, but not icdf: sample is then not available either.

    Math:
        f(x) = y_k + (y_{k+1} - y_k) * (x - x_k) / (x_{k+1} - x_k) for x_k <= x <= x_{k+1}, with (x_k, y_k)
        the grid given to set_method.

    Args:
        shape (Shape): Shape of the distribution.
    """

    pdf_approx: LinearInterpolator | None
    cdf_approx: LinearInterpolator | None
    icdf_approx: LinearInterpolator | None
    cf_approx: LinearInterpolator | None
    _mean: NDArray[np.float64] | None
    _var: NDArray[np.float64] | None
    _shape: Shape

    def __init__(self, shape: Shape):
        self._shape = tuple(shape)
        self.pdf_approx = None
        self.cdf_approx = None
        self.icdf_approx = None
        self.cf_approx = None
        self._mean = None
        self._var = None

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

    def set_method(
        self,
        method: Literal["pdf", "cdf", "icdf", "cf"],
        x_grid: Value | Probability | Frequency,
        y_grid: Value | Density | Probability | CharacteristicValue,
        left_continuous: bool = False,
    ):
        """Set a method from its values on a grid.

        Args:
            method (Literal["pdf", "cdf", "icdf", "cf"]): Method to set.
            x_grid (Value | Probability | Frequency): Arguments of the method, strictly increasing along axis 0, or
                non decreasing if left_continuous. Shape (n_grid,) shared by all elements, or (n_grid, *shape).
            y_grid (Value | Density | Probability | CharacteristicValue): Values of the method on x_grid.
                Shape (n_grid, *shape).
            left_continuous (bool): Allow repeated values in x_grid, each one a vertical jump of the method where it
                takes the first value of the repeated points (left continuity). Typically the icdf of a cdf with
                plateaus. See docs/linear_interpolation.md.
        """
        x_grid = np.asarray(x_grid, dtype=np.float64)
        y_grid = np.asarray(
            y_grid, dtype=np.complex128 if method == "cf" else np.float64
        )
        check_shapes(y_grid.shape[1:], self.shape, mode="strict")

        match method:
            case "pdf":
                self.pdf_approx = LinearInterpolator(
                    x_grid, y_grid, left_continuous=left_continuous
                )
            case "cdf":
                self.cdf_approx = LinearInterpolator(
                    x_grid, y_grid, left_continuous=left_continuous
                )
            case "icdf":
                self.icdf_approx = LinearInterpolator(
                    x_grid, y_grid, left_continuous=left_continuous
                )
            case "cf":
                self.cf_approx = LinearInterpolator(
                    x_grid, y_grid, left_continuous=left_continuous
                )
            case _:
                raise InvalidArgumentError(f"Unknown method {method!r}")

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

    def _interpolate(
        self, interpolator: LinearInterpolator, x: NDArray[np.float64], **kwargs
    ) -> NDArray:
        """Evaluate an interpolator on x, flattening its leading axes into the grid axis of the numpy engine."""
        n_lead = x.ndim - len(self.shape)
        lead, trailing = x.shape[:n_lead], x.shape[n_lead:]
        # int(np.prod(lead)) rather than reshape(-1, ...), which is ambiguous when a leading axis has size 0
        flat = x.reshape((int(np.prod(lead)), *trailing))
        return interpolator(flat, **kwargs).reshape(x.shape)

    @check_attr_set("pdf_approx")
    def _pdf(self, x: Value) -> Density:
        return self._interpolate(self.pdf_approx, x, outside="fill", fill_value=0)

    @check_attr_set("cdf_approx")
    def _cdf(self, x: Value) -> Probability:
        return np.clip(
            self._interpolate(self.cdf_approx, x, outside="extrapolate"), 0, 1
        )

    @check_attr_set("icdf_approx")
    def _icdf(self, x: Probability) -> Value:
        return self._interpolate(self.icdf_approx, x, outside="extrapolate")

    @check_attr_set("cf_approx")
    def _cf(self, t: Frequency) -> CharacteristicValue:
        # The characteristic function vanishes at infinity for a distribution with a density
        return self._interpolate(self.cf_approx, t, outside="fill", fill_value=0)
