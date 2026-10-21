from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from stats_toolbox.numpy_engine.checks import (
    check_indexes_along_axis,
    check_no_nan,
    check_shapes,
    check_sorted_ascending,
    check_sufficient_size,
)


def expand_single_slice(values: NDArray, grid: NDArray) -> tuple[NDArray, bool]:
    """Add a first axis to values if they are a single slice of the grid (shape (m1,m2,...,mN)).
    A scalar is a single slice of a 1D grid."""
    values = np.asarray(values)
    single_slice = values.shape == grid.shape[1:]
    if single_slice:
        values = np.expand_dims(values, axis=0)
    return values, single_slice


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
    """Count the grid points strictly lower than each value, along the first dimension.
    The search strategy depends on the shapes, to limit the computation cost and memory usage.

    Args:
        values (NDArray[np.float64]): Values to compare to the grid. Shape (n_values,m1,m2,...mN)
        grid (NDArray[np.float64]): Reference grid, sorted along the first dimension. Shape (n_grid,m1,m2,...,mN) or (n_grid,)

    Returns:
        NDArray[np.int64]: Number of grid points lower than each value, in the same shape as values.
    """

    # 1D grid shared by all values: binary search
    if grid.ndim == 1:
        return np.searchsorted(grid, values, side="left")

    n_values, n_grid = values.shape[0], grid.shape[0]

    # Few values: direct comparison with the whole grid, one slice of values at a time
    if n_values <= max(1, int(np.log2(n_grid))):
        return np.stack(
            [np.count_nonzero(grid < values_slice, axis=0) for values_slice in values]
        )

    # Many values: sort values and grid together, and count the grid points preceding each value
    # Stable sort with values placed first, so that grid points equal to a value are not counted
    merged = np.concatenate([values, grid], axis=0)
    order = np.argsort(merged, axis=0, kind="stable")
    counts = np.empty(merged.shape, dtype=np.int64)
    np.put_along_axis(counts, order, np.cumsum(order >= n_values, axis=0), axis=0)
    return counts[:n_values]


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

    If the grid is 1D (shape (n_grid,)), this same grid is used as reference for every element of the values:
    there are no secondary dimensions to match, so the values can have any shape.

    Args:
        values (NDArray[np.float64]): Values to compare to the elements of the array. Shape (n_values,m1,m2,...mN)
        grid (NDArray[np.float64]): Reference grid to get indexes from. Shape (n_grid,m1,m2,...,mN) or (n_grid,)
        make_checks (bool): Perform health checks for NaNs and shapes before operations

    Returns:
        IndexSearchResults: Search results with the segments index and identification of the values out of bounds.
    """

    values, single_value_slice = expand_single_slice(values, grid)

    if make_checks:
        check_no_nan(grid)
        check_sorted_ascending(grid)
        check_sufficient_size(grid, axis=0, min_size=2)
        if grid.ndim > 1:
            check_shapes(values.shape, grid.shape, mode="secondary_dims")

    # Count the number of grid points inferior to the value to get the index of the segment
    indexes = count_lower_grid_points(values, grid) - 1
    indexes = np.clip(indexes, 0, grid.shape[0] - 2)

    # Save values that were outside
    outside_values = np.logical_or(values < grid[0], values > grid[-1])

    # Squeeze to remove possible expanded dims that were added at the start
    if single_value_slice:
        indexes = indexes.squeeze(axis=0)
        outside_values = outside_values.squeeze(axis=0)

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
        indexes (NDArray[np.int64]): Indexes to get from the array. Shape (n_indexes,m1,m2,...mN)
        grid (NDArray[np.float64]): Reference grid to get values from. Shape (n_grid,m1,m2,...mN) or (n_grid,)
        make_checks (bool): Perform health checks for NaNs and shapes before operations

    Returns:
        NDArray[np.float64]: Values for each index, in the same shape as indexes.
    """

    # 1D grid shared by all indexes: direct indexing
    if grid.ndim == 1:
        if make_checks:
            check_indexes_along_axis(indexes, grid, axis=0)
        return grid[indexes]

    indexes, single_index_slice = expand_single_slice(indexes, grid)

    if make_checks:
        check_shapes(indexes.shape, grid.shape, mode="secondary_dims")
        check_indexes_along_axis(indexes, grid, axis=0)

    # Use the indexes along first axis to get the corresponding values
    values = np.take_along_axis(grid, indexes, axis=0)

    # Squeeze to remove possible expanded dims that were added at the start
    if single_index_slice:
        values = values.squeeze(axis=0)

    return values
