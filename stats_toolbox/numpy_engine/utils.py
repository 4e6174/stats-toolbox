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


@dataclass
class IndexSearchResults:
    """Data class containing two arrays of same shape, used to structure the output of multi_dim_index_search."""

    # Index of the segments for each value
    indexes: NDArray[np.int64]

    # Booleans to identify if values were outside of the bounds of the array
    outside_values: NDArray[np.bool_]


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

    Args:
        values (NDArray[np.float64]): Values to compare to the elements of the array. Shape (n_values,m1,m2,...mN)
        grid (NDArray[np.float64]): Reference grid to get indexes from. Shape (n_grid,m1,m2,...,mN)
        make_checks (bool): Perform health checks for NaNs and shapes before operations

    Returns:
        IndexSearchResults: Search results with the segments index and identification of the values out of bounds.
    """

    # To use array operations in any case
    values = np.atleast_1d(values)

    # To allow single value slices (shape (m1,m2,...,mN)) instead of arrays, add a dim on first axis
    single_value_slice = (grid.ndim > 1) and (values.shape == grid.shape[1:])
    if single_value_slice:
        values = np.expand_dims(values, axis=0)

    if make_checks:
        check_no_nan(grid)
        check_sorted_ascending(grid)
        check_sufficient_size(grid, axis=0, min_size=2)
        check_shapes(values, grid, secondary_dims=True)

    # Make a matrix of boolean to identify, for each value, the elements of the grid that are bigger than the value
    matrix_bool = np.expand_dims(grid, axis=-1).swapaxes(0, -1) >= np.expand_dims(
        values, axis=-1
    )
    # Take the argmax across elements of the grid to get the index of the first element superior to the value, for each value
    indexes = matrix_bool.argmax(axis=-1)

    # Subtract 1 to get the left side of the segment for each value (biggest inferior element)
    indexes = indexes - 1

    # Identify the values outside of the bounds
    # Create boolean arrays of the same shape as values with True if the searched value was outside of the extreme values of the grid
    mask_lower = values < grid[0]  # (n_values,m1,m2,...mN)
    mask_upper = values > grid[-1]  # (n_values,m1,m2,...mN)

    # For these values, we assign the first and last segments
    # Doing so, we can extend the first and last segments to get approximations for the values outside of the extreme values of the grid
    indexes[mask_lower] = 0  # broadcast to all values affected by the mask
    indexes[mask_upper] = (
        grid.shape[0] - 2
    )  # broadcast to all values affected by the mask

    # Save values that were outside
    outside_values = np.logical_or(mask_lower, mask_upper)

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

    Args:
        indexes (NDArray[np.int64]): Indexes to get from the array. Shape (n_indexes,m1,m2,...mN)
        grid (NDArray[np.float64]): Reference grid to get values from. Shape (n_grid,m1,m2,...mN)
        make_checks (bool): Perform health checks for NaNs and shapes before operations

    Returns:
        NDArray[np.float64]: Values for each index, in the same shape as indexes.
    """

    # To use array operations in any case
    indexes = np.atleast_1d(indexes)

    # To allow single index slices (shape (m1,m2,...,mN)) instead of arrays, add a dim on first axis
    single_index_slice = (grid.ndim > 1) and (indexes.shape == grid.shape[1:])
    if single_index_slice:
        indexes = np.expand_dims(indexes, axis=0)

    if make_checks:
        check_shapes(indexes, grid, secondary_dims=True)
        check_indexes_along_axis(indexes, grid, axis=0)

    # Use the indexes along first axis to get the corresponding values
    values = np.take_along_axis(grid, indexes, axis=0)

    # Squeeze to remove possible expanded dims that were added at the start
    if single_index_slice:
        values = values.squeeze(axis=0)

    return values
