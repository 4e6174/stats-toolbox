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
from stats_toolbox._numpy_engine.utils import append_unit_axes
from stats_toolbox.errors import GridError


class LinearInterpolator:
    """Piecewise linear interpolation of a function known on a grid, built once and evaluated by calling it.

    Args:
        x_grid (NDArray[np.float64]): Grid of x values, strictly increasing along axis 0, or non decreasing if
            left_continuous. Shape (n_grid, m1, ..., mN), or (n_grid,) to share it between all elements of y_grid.
        y_grid (NDArray[np.float64]): Values on x_grid. Shape (n_grid, m1, ..., mN).
        make_checks (bool): Check the grids (shapes, NaNs, sorting, at least one segment of non-zero width) at
            initialization.
        left_continuous (bool): Allow repeated values in x_grid. A repeated value x_i = ... = x_j is a vertical
            jump, where the interpolation is y_i (left continuity). At the left edge, a minimum x_0 repeated up to
            x_j gives y_j. Extrapolation uses the extreme segments of non-zero width.
    """

    def __init__(
        self,
        x_grid: NDArray[np.float64],
        y_grid: NDArray[np.float64],
        make_checks: bool = True,
        left_continuous: bool = False,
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

            check_sorted_ascending(x_grid, strict=not left_continuous)

        self.x_grid = x_grid
        self.y_grid = y_grid
        self.make_checks = make_checks
        self.left_continuous = left_continuous

        # Segments of non-zero width: the only ones with a slope, and the only ones used to interpolate
        x_diffs = np.diff(x_grid, axis=0)  # (n_grid-1,m1,m2,...,mN), or (n_grid-1,)
        positive_width = x_diffs > 0

        if make_checks and not positive_width.any(axis=0).all():
            raise GridError(
                "Expected at least one segment of non-zero width in the x grid, "
                "but found a constant grid"
            )

        # First and last segments of non-zero width, for each element: argmax finds the first True along axis 0
        n_segments = x_diffs.shape[0]
        self.first_segment = np.argmax(positive_width, axis=0)
        self.last_segment = n_segments - 1 - np.argmax(positive_width[::-1], axis=0)

        # Slopes of each segment, 0 on segments of width 0, with x differences expanded over the dimensions of y if
        # the x grid is shared
        x_diffs = append_unit_axes(x_diffs, y_grid.ndim - x_grid.ndim)
        positive_width = positive_width.reshape(x_diffs.shape)
        y_diffs = np.diff(y_grid, axis=0)
        self.slopes = np.divide(
            y_diffs,
            x_diffs,
            out=np.zeros(y_diffs.shape, dtype=np.result_type(y_diffs, np.float64)),
            where=positive_width,
        )  # (n_grid-1,m1,m2,...,mN)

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
        # Strict grid: a value on a node belongs to the segment starting there, x_k <= x < x_{k+1}, where the
        # interpolation is exact. Left continuous grid: it belongs to the segment ending there, x_k < x <= x_{k+1},
        # which is never of width 0 for an interior value. The extreme segments are restricted to segments of
        # non-zero width
        index_search_results: IndexSearchResults = multi_dim_index_search(
            x,
            self.x_grid,
            side="left" if self.left_continuous else "right",
            first_segment=self.first_segment,
            last_segment=self.last_segment,
        )
        indexes = index_search_results.indexes

        # Get the lower bound of the segment surrounding each requested value, and the slope of the segment
        x_inf = multi_dim_value_search(indexes, self.x_grid)
        y_inf = multi_dim_value_search(indexes, self.y_grid)
        slopes = multi_dim_value_search(indexes, self.slopes)

        # Apply the slope from the lower bound to get the y values interpolated. Exact on the lower bound: on the
        # nodes of a strict grid, except the last one (up to rounding). On a left continuous grid, a node is the
        # upper bound of its segment: y_i at x_i = ... = x_j is exact up to rounding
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
    left_continuous: bool = False,
) -> NDArray[np.float64] | np.float64:
    """Single evaluation of a piecewise linear interpolation, see LinearInterpolator for the arguments."""

    return LinearInterpolator(
        x_grid, y_grid, make_checks=make_checks, left_continuous=left_continuous
    )(x, outside=outside, fill_value=fill_value)
