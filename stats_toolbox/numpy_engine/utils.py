from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass
class IndexSearchResults:
    """Data structure containing two arrays of same shape, used to strcture the output of multi_dim_index_search."""

    # Index of the segments for each value
    indexes: NDArray[np.int64]

    # Booleans to identify if values were outside of the bounds of the array
    outside_values: NDArray[np.bool_]


def multi_dim_index_search(
    values: NDArray[np.float64], arr: NDArray[np.float64]
) -> IndexSearchResults:
    """Identify the segments on which values are located in a given array.
    Used in multi-dimensional context: Process an array of values, and return an array of same shape with corresponding indexes
    along the first dimension for each element of the values.

    Example in 1D : the index search of [2.3,5.6] in [1,2,3,4,5,6] returns [1,4]

    Example in 2D : the index search of [[2.3,4.5],[1.7,3.4]] in [[1,1],[2,2],[3,3],[4,4],[5,5]] returns [[1,3],[0,2]]

    Opposite operation of multi_dim_value_search.

    For values lower than the min or higher than the max, associate the corresponding extreme segment (index 0 or n-2).

    Args:
        values (NDArray[np.float64]): Values to compare to the elements of the array. Shape (n_values,m1,m2,...mN)
        arr (NDArray[np.float64]): Reference array to get indexes from. Shape (n_array,m1,m2,...,mN)


    Raises:
        ValueError: If dimensions don't match

    Returns:
        IndexSearchResults: Search results with the segments index and identification of the values out of bounds.
    """

    # To use array operations in any case
    values = np.atleast_1d(values)

    # To allow single value slices (shape (m1,m2,...,mN)) instead of arrays, add a dim on first axis
    single_value_slice = (arr.ndim > 1) and (values.shape == arr.shape[1:])
    if single_value_slice:
        values = np.expand_dims(values, axis=0)

    if values.ndim > 1 and values.shape[1:] != arr.shape[1:]:
        raise ValueError(
            f"values and arr must have the same shape over secondary dimensions, got {values.shape[1:]} and {arr.shape[1:]}"
        )

    # Make a matrix of boolean to identify, for each value, the elements of arr that are bigger than the value
    matrix_bool = np.expand_dims(arr, axis=-1).swapaxes(0, -1) >= np.expand_dims(
        values, axis=-1
    )
    # Take the argmax across elements of arr to get the index of the first element superior to the value, for each value
    indexes = matrix_bool.argmax(axis=-1)

    # Substract 1 to get the left side of the segment for each value (biggest inferior element)
    indexes = indexes - np.ones_like(indexes)

    # Identify the values outside of the bounds
    # Create boolean arrays of the same shape as values with True if the searched value was outside of the extreme values of arr
    mask_lower = values <= arr.min(axis=0)  # (n_values,m1,m2,...mN)
    mask_upper = values >= arr.max(axis=0)  # (n_values,m1,m2,...mN)

    # For these values, we assign the first and last segments
    # Doing so, we can extend the first and last segments to get approximations for the values outside of the extreme values of arr
    indexes[mask_lower] = 0  # broadcast to all values affected by the mask
    indexes[mask_upper] = (
        arr.shape[0] - 2
    )  # broadcast to all values affected by the mask

    # Save values that were outside
    outside_values = np.logical_or(mask_lower, mask_upper)

    # Squeeze to remove possible expanded dims that were added at the start
    if single_value_slice:
        indexes = indexes.squeeze(axis=0)
        outside_values = outside_values.squeeze(axis=0)

    return IndexSearchResults(indexes=indexes, outside_values=outside_values)


def multi_dim_value_search(indexes: NDArray[np.float64], arr: NDArray[np.float64]):
    """Identify the elements of an array corresponding to indexes along the first dimension.
    Used in multi-dimensional context : Process an array of indexes, and return an array of same shape with corresponding values
    along the first dimension for each element of the indexes.

    Example in 1D : the index search of [1,4] in [1,2,3,4,5,6] returns [2,5]

    Example in 2D : the index search of [[1,3],[0,2]] in [[1,1],[2,2],[3,3],[4,4],[5,5]] returns [[2,4],[1,3]]

    Opposite operation of multi_dim_index_search.

    Args:
        indexes (NDArray[np.int64]): Indexes to get from the array. Shape (n_indexes,m1,m2,...mN)
        arr (NDArray[np.float64]): Reference array to get values from. Shape (n_array,m1,m2,...mN)


    Raises:
        NumToolsError: If dimensions don't match

    Returns:
        NDArray[np.float64]: Values for each index, in the same shape as indexes.
    """

    # To use array operations in any case
    indexes = np.atleast_1d(indexes)

    # To allow single index slices (shape (m1,m2,...,mN)) instead of arrays, add a dim on first axis
    single_index_slice = (arr.ndim > 1) and (indexes.shape == arr.shape[1:])
    if single_index_slice:
        indexes = np.expand_dims(indexes, axis=0)

    if indexes.ndim > 1 and indexes.shape[1:] != arr.shape[1:]:
        raise ValueError(
            f"indexes and arr must have the same shape over secondary dimensions, got {indexes.shape[1:]} and {arr.shape[1:]}"
        )

    if (indexes >= arr.shape[0]).any() or (indexes < 0).any():
        raise ValueError(
            f"Some ids out of bounds : {indexes[np.logical_or((indexes >= arr.shape[0]), (indexes < 0))]} with expected bound : {arr.shape[0]}"
        )

    # Use the indexes along first axis to get the corresponding values
    values = np.take_along_axis(arr, indexes, axis=0)

    # Squeeze to remove possible expanded dims that were added at the start
    if single_index_slice:
        values = values.squeeze(axis=0)

    return values
