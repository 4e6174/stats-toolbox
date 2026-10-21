from typing import Literal

import numpy as np
from numpy.typing import NDArray

from stats_toolbox.numpy_engine.checks import (
    check_no_nan,
    check_shapes,
    check_sorted_ascending,
    check_sufficient_size,
)
from stats_toolbox.numpy_engine.utils import (
    IndexSearchResults,
    expand_single_slice,
    multi_dim_index_search,
    multi_dim_value_search,
)


class LinearInterpolator:
    """Piecewise linear interpolation of a function known on a grid.
    The slopes of the segments are computed once at initialization, to speed up repeated evaluations.

    Args:
        x_grid (NDArray[np.float64]): Grid of x values, sorted along the first dimension. Shape (n_grid,m1,m2,...,mN),
            or (n_grid,) to share the same grid for all elements of y_grid
        y_grid (NDArray[np.float64]): Grid of y values. Shape (n_grid,m1,m2,...,mN)
        make_checks (bool): Perform health checks for NaNs, shapes and sorting before operations
    """

    def __init__(
        self,
        x_grid: NDArray[np.float64],
        y_grid: NDArray[np.float64],
        make_checks: bool = True,
    ) -> None:

        if make_checks:
            check_shapes(
                x_grid.shape,
                y_grid.shape,
                mode="first_dim" if x_grid.ndim == 1 else "strict",
            )

            check_sufficient_size(x_grid, axis=0, min_size=2)

            check_no_nan(x_grid)
            check_no_nan(y_grid)

            check_sorted_ascending(x_grid, strict=True)

        self.x_grid = x_grid
        self.y_grid = y_grid
        self.make_checks = make_checks

        # Slopes of each segment, with x differences expanded over the dimensions of y if the x grid is shared
        x_diffs = np.diff(x_grid, axis=0)
        x_diffs = x_diffs.reshape(x_diffs.shape + (1,) * (y_grid.ndim - x_grid.ndim))
        self.slopes = np.diff(y_grid, axis=0) / x_diffs  # (n_grid-1,m1,m2,...,mN)

    def __call__(
        self,
        x: NDArray[np.float64] | float,
        outside: Literal["extrapolate", "fill", "clip"] = "extrapolate",
        fill_value: float = np.nan,
    ) -> NDArray[np.float64] | np.float64:

        x = np.asarray(x)
        if x.ndim == 0 and self.y_grid.ndim > 1:
            # Scalar evaluated at the same point for every secondary dimension of y
            x = np.broadcast_to(x, self.y_grid.shape[1:])

        if self.make_checks:
            check_no_nan(x)
            if self.y_grid.ndim > 1:
                check_shapes(
                    expand_single_slice(x, self.y_grid)[0].shape,
                    self.y_grid.shape,
                    mode="secondary_dims",
                )

        # Restrict x values to the bounds of the grid, to get the extreme y values outside
        if outside == "clip":
            x = np.clip(x, self.x_grid[0], self.x_grid[-1])

        # Search the corresponding index of the x values in the grid
        index_search_results: IndexSearchResults = multi_dim_index_search(
            x, self.x_grid
        )

        # Get the lower bound of the segment surrounding each requested value, and the slope of the segment
        x_inf = multi_dim_value_search(index_search_results.indexes, self.x_grid)
        y_inf = multi_dim_value_search(index_search_results.indexes, self.y_grid)
        slopes = multi_dim_value_search(index_search_results.indexes, self.slopes)

        # Apply the slope from the lower bound to get the y values interpolated
        y = y_inf + slopes * (x - x_inf)

        if outside == "fill":
            y = np.where(index_search_results.outside_values, fill_value, y)

        # Convert 0-d arrays to numpy scalars, for consistent outputs with scalar inputs
        return y[()]


def linear_interpolation(
    x: NDArray[np.float64] | float,
    x_grid: NDArray[np.float64],
    y_grid: NDArray[np.float64],
    outside: Literal["extrapolate", "fill", "clip"] = "extrapolate",
    fill_value: float = np.nan,
    make_checks: bool = True,
) -> NDArray[np.float64] | np.float64:
    """Single evaluation of a piecewise linear approximation, see LinearInterpolator"""

    return LinearInterpolator(x_grid, y_grid, make_checks=make_checks)(
        x, outside=outside, fill_value=fill_value
    )
