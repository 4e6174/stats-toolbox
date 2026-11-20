"""Piecewise linear interpolation on grids.

Convention of the numpy engine, different from the broadcasting rule of the distributions: axis 0 is the axis
of the grid points, and the following axes (m1,...,mN) are batch axes. See stats_toolbox.numpy_engine.grid_search.
"""

from typing import Literal

import numpy as np
from numpy.typing import NDArray

from stats_toolbox.numpy_engine.checks import (
    check_no_nan,
    check_shapes,
    check_sorted_ascending,
    check_sufficient_size,
)
from stats_toolbox.numpy_engine.grid_search import (
    IndexSearchResults,
    check_values_match_grid,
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
        make_checks (bool): Perform health checks for NaNs, shapes and sorting of the grids at initialization

    Evaluation: if y_grid has secondary dimensions, x must have the same number of dimensions (n_values,k1,...,kN),
    with (m1,...,mN) broadcastable to (k1,...,kN), even when the x grid is shared (write x[None] for a single point
    per element). Otherwise x can have any shape. The output has the shape of x. The shape of x
    is always checked, whatever make_checks. NaN values in x propagate to the output.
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

        x = np.asarray(x, dtype=np.float64)

        # Cheap check, always performed: the y grid sets the shape of x, even with a shared x grid
        check_values_match_grid(x, self.y_grid)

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
