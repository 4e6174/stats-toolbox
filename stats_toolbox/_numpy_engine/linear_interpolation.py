"""Piecewise linear interpolation on grids.

Convention of the numpy engine, different from the broadcasting rule of the distributions: axis 0 is the axis
of the grid points, and the following axes (m1,...,mN) are batch axes. See stats_toolbox._numpy_engine.grid_search.
"""

from typing import Literal

import numpy as np
from numpy.typing import NDArray

from stats_toolbox._numpy_engine.checks import (
    check_no_nan,
    check_shapes,
    check_sorted_ascending,
    check_sufficient_size,
)
from stats_toolbox._numpy_engine.grid_search import (
    IndexSearchResults,
    check_values_match_grid,
    multi_dim_index_search,
    multi_dim_value_search,
)


class LinearInterpolator:
    """Piecewise linear interpolation of a function known on a grid, built once and evaluated by calling it.

    Args:
        x_grid (NDArray[np.float64]): Grid of x values, strictly increasing along axis 0. Shape (n_grid, m1, ..., mN),
            or (n_grid,) to share it between all elements of y_grid.
        y_grid (NDArray[np.float64]): Values on x_grid. Shape (n_grid, m1, ..., mN).
        make_checks (bool): Check the grids (shapes, NaNs, sorting) at initialization.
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
        """Evaluate the interpolation.

        Args:
            x (NDArray[np.float64] | float): Points. Any shape if y_grid is 1D, otherwise (n_values, k1, ..., kN)
                with (m1, ..., mN) broadcastable to (k1, ..., kN): write x[None] for a single point per element.
            outside (Literal["extrapolate", "fill", "clip"]): Behavior outside the grid: extend the extreme
                segments, return fill_value, or return the extreme values.
            fill_value (float): Value outside the grid when outside is "fill".

        Returns:
            NDArray[np.float64] | np.float64: Interpolated values, in the shape of x.
        """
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
    """Single evaluation of a piecewise linear interpolation, see LinearInterpolator for the arguments."""

    return LinearInterpolator(x_grid, y_grid, make_checks=make_checks)(
        x, outside=outside, fill_value=fill_value
    )
