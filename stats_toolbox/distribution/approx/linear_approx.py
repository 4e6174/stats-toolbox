from typing import ClassVar, Literal

import numpy as np
from numpy.typing import NDArray

from stats_toolbox._numpy_engine.checks import (
    check_shapes,
)
from stats_toolbox._numpy_engine.linear_interpolation import LinearInterpolator
from stats_toolbox.distribution.special import PlaceholderDistribution
from stats_toolbox.errors import InvalidArgumentError
from stats_toolbox.typing import (
    CharacteristicValue,
    Density,
    Frequency,
    Probability,
    Value,
)

# Behavior outside the grid: pdf and cf are 0, cdf (clipped to [0, 1] afterwards) and icdf are extrapolated.
# The characteristic function vanishes at infinity for a distribution with a density.
OUTSIDE = {
    "pdf": {"outside": "fill", "fill_value": 0},
    "cdf": {"outside": "extrapolate"},
    "icdf": {"outside": "extrapolate"},
    "cf": {"outside": "fill", "fill_value": 0},
}


class LinearApproxDistribution(PlaceholderDistribution):
    """Distribution whose methods are piecewise linear approximations on grids.

    Created empty, its methods and properties are then set with set_method and set_property. Using one that
    is not set raises UnsupportedOperationError. Outside their grid, pdf and cf are 0, cdf and icdf are
    extrapolated.

    It is also the result of stats_toolbox.convolution.convolve, which sets pdf, cdf, icdf and cf, and mean and var
    when all its inputs provide them. sample is then available.

    Math:
        f(x) = y_k + (y_{k+1} - y_k) * (x - x_k) / (x_{k+1} - x_k) for x_k <= x <= x_{k+1}, with (x_k, y_k)
        the grid given to set_method.

    Args:
        shape (Shape): Shape of the distribution.
    """

    _cls_default_name: ClassVar[str] = "Linear Approximation"

    def set_method(  # type: ignore[override]  # grids instead of a function
        self,
        method: Literal["pdf", "cdf", "icdf", "cf"],
        x_grid: Value | Probability | Frequency,
        y_grid: Value | Density | Probability | CharacteristicValue,
        left_continuous: bool = False,
    ):
        """Set a method from its values on a grid, interpolated linearly.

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

        if method not in OUTSIDE:
            raise InvalidArgumentError(f"Unknown method {method!r}")
        interpolator = LinearInterpolator(
            x_grid, y_grid, left_continuous=left_continuous
        )
        outside = OUTSIDE[method]

        def func(x: NDArray[np.float64]) -> NDArray:
            res = self._interpolate(interpolator, x, **outside)
            return np.clip(res, 0, 1) if method == "cdf" else res

        super().set_method(method, func)

    def _interpolate(
        self, interpolator: LinearInterpolator, x: NDArray[np.float64], **kwargs
    ) -> NDArray:
        """Evaluate an interpolator on x, flattening its leading axes into the grid axis of the numpy engine."""
        n_lead = x.ndim - len(self.shape)
        lead, trailing = x.shape[:n_lead], x.shape[n_lead:]
        # int(np.prod(lead)) rather than reshape(-1, ...), which is ambiguous when a leading axis has size 0
        flat = x.reshape((int(np.prod(lead)), *trailing))
        return interpolator(flat, **kwargs).reshape(x.shape)
