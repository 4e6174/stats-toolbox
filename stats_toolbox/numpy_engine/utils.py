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

import numpy as np
from numpy.typing import NDArray

from stats_toolbox.errors import ShapeError
from stats_toolbox.numpy_engine.checks import (
    check_indexes_along_axis,
    check_no_nan,
    check_shapes,
    check_sorted_ascending,
    check_sufficient_size,
)


def check_values_match_grid(values: NDArray, grid: NDArray) -> None:
    """Check that values (n_values,m1,...,mN) match a grid (n_grid,g1,...,gN): same number of dimensions, and
    secondary dimensions of the grid broadcastable to those of the values. Any shape matches a 1D grid.
    This check is cheap and always performed."""
    if grid.ndim > 1:
        if values.ndim != grid.ndim:
            raise ShapeError(
                f"Expected values with {grid.ndim} dimensions like the grid, got shape {values.shape}"
            )
        check_shapes(grid.shape[1:], values.shape[1:], mode="broadcast_to")


@dataclass
class IndexSearchResults:
    """Data class containing two arrays of same shape, used to structure the output of multi_dim_index_search."""

    # Index of the segments for each value
    indexes: NDArray[np.int64]

    # Booleans to identify if values were outside of the bounds of the array
    outside_values: NDArray[np.bool_]


def count_lower_grid_points(
    values: NDArray[np.float64], grid: NDArray[np.float64]
) -> NDArray[np.int64]:
    """Count the grid points lower than or equal to each value, along the first dimension.
    The search strategy depends on the shapes, to limit the computation cost and memory usage.

    Counting the grid points equal to a value places a value on a grid point at the start of the following
    segment, so that a linear interpolation returns the value of the grid exactly at its points.

    Args:
        values (NDArray[np.float64]): Values to compare to the grid. Any shape if the grid is 1D,
            shape (n_values,m1,m2,...mN) otherwise
        grid (NDArray[np.float64]): Reference grid, sorted along the first dimension. Shape (n_grid,m1,m2,...,mN) or (n_grid,)

    Returns:
        NDArray[np.int64]: Number of grid points lower than or equal to each value, in the same shape as values.
    """

    # 1D grid shared by all values: binary search
    if grid.ndim == 1:
        return np.searchsorted(grid, values, side="right")

    n_values, n_grid = values.shape[0], grid.shape[0]

    # No values: nothing to compare
    if n_values == 0:
        return np.zeros(values.shape, dtype=np.int64)

    # Few values: direct comparison with the whole grid, one slice of values at a time
    if n_values <= max(1, int(np.log2(n_grid))):
        return np.stack(
            [np.count_nonzero(grid <= values_slice, axis=0) for values_slice in values]
        )

    # Many values: sort grid and values together, and count the grid points preceding each value
    # Stable sort with the grid placed first, so that grid points equal to a value are counted
    # The grid is first broadcast to the secondary dimensions of the values, to be concatenated with them
    grid = np.broadcast_to(grid, (n_grid, *values.shape[1:]))
    merged = np.concatenate([grid, values], axis=0)
    order = np.argsort(merged, axis=0, kind="stable")
    counts = np.empty(merged.shape, dtype=np.int64)
    np.put_along_axis(counts, order, np.cumsum(order < n_grid, axis=0), axis=0)
    return counts[n_grid:]


def multi_dim_index_search(
    values: NDArray[np.float64], grid: NDArray[np.float64], make_checks: bool = False
) -> IndexSearchResults:
    """Identify the segments on which values are located in a given grid.
    Used in multi-dimensional context: Process an array of values, and return an array of same shape with corresponding indexes
    along the first dimension for each element of the values.

    Example in 1D : the index search of [2.3,5.6] in [1,2,3,4,5,6] returns [1,4]

    Example in 2D : the index search of [[2.3,4.5],[1.7,3.4]] in [[1,1],[2,2],[3,3],[4,4],[5,5]] returns [[1,3],[0,2]]

    Opposite operation of multi_dim_value_search.

    For values lower than the min or higher than the max, associate the corresponding extreme segment (index 0 or n-2).
    NaN values are not outside: their index is meaningless, and they propagate through the interpolation.

    If the grid is 1D (shape (n_grid,)), this same grid is used as reference for every element of the values:
    there are no secondary dimensions to match, so the values can have any shape.

    Args:
        values (NDArray[np.float64]): Values to compare to the elements of the array. Any shape if the grid is 1D,
            shape (n_values,m1,m2,...mN) otherwise
        grid (NDArray[np.float64]): Reference grid to get indexes from. Shape (n_grid,m1,m2,...,mN) or (n_grid,)
        make_checks (bool): Perform health checks for NaNs and sorting of the grid before operations.
            The shape of the values is always checked.

    Returns:
        IndexSearchResults: Search results with the segments index and identification of the values out of bounds.
    """

    values = np.asarray(values)
    check_values_match_grid(values, grid)

    if make_checks:
        check_no_nan(grid)
        check_sorted_ascending(grid)
        check_sufficient_size(grid, axis=0, min_size=2)

    # Count the number of grid points inferior to the value to get the index of the segment
    indexes = count_lower_grid_points(values, grid) - 1
    indexes = np.clip(indexes, 0, grid.shape[0] - 2)

    # Save values that were outside
    outside_values = np.logical_or(values < grid[0], values > grid[-1])

    return IndexSearchResults(indexes=indexes, outside_values=outside_values)


def multi_dim_value_search(
    indexes: NDArray[np.int64], grid: NDArray[np.float64], make_checks: bool = False
) -> NDArray[np.float64]:
    """Identify the elements of a grid corresponding to indexes along the first dimension.
    Used in multi-dimensional context : Process an array of indexes, and return an array of same shape with corresponding values
    along the first dimension for each element of the indexes.

    Example in 1D : the value search of [1,4] in [1,2,3,4,5,6] returns [2,5]

    Example in 2D : the value search of [[1,3],[0,2]] in [[1,1],[2,2],[3,3],[4,4],[5,5]] returns [[2,4],[1,3]]

    Opposite operation of multi_dim_index_search.

    If the grid is 1D (shape (n_grid,)), this same grid is used as reference for every element of the indexes:
    there are no secondary dimensions to match, so the indexes can have any shape.

    Args:
        indexes (NDArray[np.int64]): Indexes to get from the array. Any shape if the grid is 1D,
            shape (n_indexes,m1,m2,...mN) otherwise
        grid (NDArray[np.float64]): Reference grid to get values from. Shape (n_grid,m1,m2,...mN) or (n_grid,)
        make_checks (bool): Check that the indexes are within the grid. The shape of the indexes is always checked.

    Returns:
        NDArray[np.float64]: Values for each index, in the same shape as indexes.
    """

    indexes = np.asarray(indexes)
    check_values_match_grid(indexes, grid)

    if make_checks:
        check_indexes_along_axis(indexes, grid, axis=0)

    # 1D grid shared by all indexes: direct indexing
    if grid.ndim == 1:
        return grid[indexes]

    # Use the indexes along first axis to get the corresponding values
    return np.take_along_axis(grid, indexes, axis=0)
