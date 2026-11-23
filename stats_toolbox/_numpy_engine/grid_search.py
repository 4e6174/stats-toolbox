"""Search tools on grids sorted along their first axis.

Convention of the numpy engine, different from the broadcasting rule of the distributions: axis 0 is the axis
of the grid points, and the following axes (m1,...,mN) are batch axes. The axis of the points is never guessed
from a coincidence of shapes:
- a 1D grid (n_grid,) is shared by all values, which can have any shape, scalars included;
- a grid (n_grid,g1,...,gN) requires values (n_values,m1,...,mN) with the same number of dimensions, (g1,...,gN)
  broadcastable to (m1,...,mN): a grid axis of size 1 is shared. For a single point per element, the caller
  writes values[None]. Outputs have the shape of the values.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from stats_toolbox._numpy_engine.checks import (
    check_indexes_along_axis,
    check_no_nan,
    check_shapes,
    check_sorted_ascending,
    check_sufficient_size,
)
from stats_toolbox.errors import InvalidArgumentError, ShapeError


def check_values_match_grid(values: NDArray, grid: NDArray) -> None:
    """Check that values match a grid: same number of dimensions, and grid batch broadcastable to the values
    batch. Any shape matches a 1D grid."""
    if grid.ndim > 1:
        if values.ndim != grid.ndim:
            raise ShapeError(
                f"Expected values with {grid.ndim} dimensions like the grid, got shape {values.shape}"
            )
        check_shapes(grid.shape[1:], values.shape[1:], mode="broadcast_to")


@dataclass
class IndexSearchResults:
    """Output of multi_dim_index_search: segment indexes, and mask of the values outside the grid."""

    # Index of the segments for each value
    indexes: NDArray[np.int64]

    # Booleans to identify if values were outside of the bounds of the array
    outside_values: NDArray[np.bool_]


def count_lower_grid_points(
    values: NDArray[np.float64],
    grid: NDArray[np.float64],
    side: Literal["left", "right"] = "right",
) -> NDArray[np.int64]:
    """Count the grid points lower than or equal to each value ("right") or strictly lower ("left"), along the
    first dimension. The output has the shape of values."""

    if side not in ("left", "right"):
        raise InvalidArgumentError(f"Expected side 'left' or 'right', got {side!r}")

    # 1D grid shared by all values: binary search
    if grid.ndim == 1:
        return np.searchsorted(grid, values, side=side)

    n_values, n_grid = values.shape[0], grid.shape[0]

    # No values: nothing to compare
    if n_values == 0:
        return np.zeros(values.shape, dtype=np.int64)

    # Few values: direct comparison with the whole grid, one slice of values at a time
    if n_values <= max(1, int(np.log2(n_grid))):
        compare = np.less if side == "left" else np.less_equal
        return np.stack(
            [
                np.count_nonzero(compare(grid, values_slice), axis=0)
                for values_slice in values
            ]
        )

    # Many values: sort grid and values together, and count the grid points preceding each value
    # Stable sort: among equal elements, the one placed first in the concatenation comes first. The grid goes
    # first to count the grid points equal to a value ("right"), and last not to count them ("left")
    # The grid is first broadcast to the secondary dimensions of the values, to be concatenated with them
    grid = np.broadcast_to(grid, (n_grid, *values.shape[1:]))
    if side == "right":
        merged = np.concatenate([grid, values], axis=0)
        values_part = slice(n_grid, None)
    else:
        merged = np.concatenate([values, grid], axis=0)
        values_part = slice(None, n_values)
    order = np.argsort(merged, axis=0, kind="stable")
    is_grid_point = (order < n_grid) if side == "right" else (order >= n_values)
    counts = np.empty(merged.shape, dtype=np.int64)
    np.put_along_axis(counts, order, np.cumsum(is_grid_point, axis=0), axis=0)
    return counts[values_part]


def multi_dim_index_search(
    values: NDArray[np.float64],
    grid: NDArray[np.float64],
    make_checks: bool = False,
    side: Literal["left", "right"] = "right",
    first_segment: int | NDArray[np.int64] = 0,
    last_segment: int | NDArray[np.int64] | None = None,
) -> IndexSearchResults:
    """Index of the grid segment containing each value, along the first dimension, in the shape of values.
    Values outside the grid get the extreme segment, and are flagged in the result.

    The segment k of a value is the one with x_k <= value < x_{k+1} if side is "right", and
    x_k < value <= x_{k+1} if side is "left". The indexes are clipped to [first_segment, last_segment], the extreme
    segments by default. Both can be arrays with one value per element of the batch, shape (m1,...,mN)
    broadcastable to the batch of the values.

    Use: with repeated points at the edges of the grid, the extreme segments can have a width of 0, e.g. [0, 0] for
    [0, 0, 0, 1, 2]. With side "left", an interior value never falls on a segment of width 0, but the clipping of
    values on or beyond an edge would send them to one. first_segment and last_segment then give the first and last
    segments of non-zero width, which are used instead, also to extrapolate. They depend on the element of the
    batch, since each grid has its own repeated points.
    """

    values = np.asarray(values)
    check_values_match_grid(values, grid)

    if make_checks:
        check_no_nan(grid)
        check_sorted_ascending(grid)
        check_sufficient_size(grid, axis=0, min_size=2)

    if last_segment is None:
        last_segment = grid.shape[0] - 2

    # Count the number of grid points inferior to the value to get the index of the segment
    indexes = count_lower_grid_points(values, grid, side=side) - 1
    indexes = np.clip(indexes, first_segment, last_segment)

    # Save values that were outside
    outside_values = np.logical_or(values < grid[0], values > grid[-1])

    return IndexSearchResults(indexes=indexes, outside_values=outside_values)


def multi_dim_value_search(
    indexes: NDArray[np.int64], grid: NDArray[np.float64], make_checks: bool = False
) -> NDArray[np.float64]:
    """Grid values at the given indexes along the first dimension, in the shape of indexes.
    Inverse of multi_dim_index_search."""

    indexes = np.asarray(indexes)
    check_values_match_grid(indexes, grid)

    if make_checks:
        check_indexes_along_axis(indexes, grid, axis=0)

    # 1D grid shared by all indexes: direct indexing
    if grid.ndim == 1:
        return grid[indexes]

    # Use the indexes along first axis to get the corresponding values
    return np.take_along_axis(grid, indexes, axis=0)
