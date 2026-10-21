from typing import Literal

import numpy as np
from numpy.typing import NDArray


class NumpyEngineError(Exception):
    """Error raised by the checks of the numpy engine module."""


def check_has_axis(arr: NDArray, axis: int) -> None:
    """Check that an array has the requested axis"""
    if arr.ndim <= axis:
        raise NumpyEngineError(
            f"Expected operations along axis {axis} but got an array with {arr.ndim} dimensions"
        )


def check_sufficient_size(arr: NDArray, axis: int, min_size: int) -> None:
    """Check that an array has a sufficient size along a given axis"""

    check_has_axis(arr, axis)

    if arr.shape[axis] < min_size:
        raise NumpyEngineError(
            f"Expected minimum size {min_size} along axis {axis} but got size {arr.shape[axis]}"
        )


def check_no_nan(arr: NDArray) -> None:
    """Check that an array doesn't contain NaNs"""

    nan_mask = np.isnan(arr)

    if nan_mask.any():
        raise NumpyEngineError(
            f"Expected array without NaN values, "
            f"but found {np.count_nonzero(nan_mask)} NaN value(s), first at index {tuple(np.argwhere(nan_mask)[0].tolist())}"
        )


def check_sorted_ascending(arr: NDArray[np.float64], strict: bool = False) -> None:
    """Check that an array is sorted along the first dimension"""

    # Differences between consecutive elements along the first dimension
    diffs = np.diff(arr, axis=0)  # (n_array-1,m1,m2,...,mN)

    # Comparisons with NaN are always False, so NaN values are reported as unsorted
    sorted_mask = diffs > 0 if strict else diffs >= 0

    if not sorted_mask.all():
        # Position of the first element breaking the order (index along the first dimension refers to the second element of the pair)
        first_error = np.argwhere(~sorted_mask)[0]
        first_error[0] += 1
        raise NumpyEngineError(
            f"Expected array sorted in {'strictly ' if strict else ''}ascending order along the first dimension, "
            f"but found {np.count_nonzero(~sorted_mask)} unsorted element(s), first at index {tuple(first_error.tolist())}"
        )


def check_shapes(
    arr_1: NDArray,
    arr_2: NDArray,
    mode: Literal["strict", "broadcast", "secondary_dims", "first_dim"] = "strict",
) -> None:
    """Check two arrays have compatible shapes"""

    if mode == "strict" and arr_1.shape != arr_2.shape:
        raise NumpyEngineError(
            f"Expected arrays of same shapes but got {arr_1.shape} and {arr_2.shape}"
        )

    if mode == "broadcast":
        try:
            np.broadcast_shapes(arr_1.shape, arr_2.shape)
        except ValueError:
            raise NumpyEngineError(
                f"Expected arrays of broadcastable shapes but got {arr_1.shape} and {arr_2.shape}"
            )

    if mode == "secondary_dims" and arr_1.shape[1:] != arr_2.shape[1:]:
        raise NumpyEngineError(
            f"Expected arrays of same shape over secondary dimensions, got {arr_1.shape} and {arr_2.shape}"
        )

    if mode == "first_dim" and arr_1.shape[:1] != arr_2.shape[:1]:
        raise NumpyEngineError(
            f"Expected arrays of same size along the first dimension, got {arr_1.shape} and {arr_2.shape}"
        )


def check_indexes_along_axis(
    indexes: NDArray[np.int64], arr: NDArray, axis: int
) -> None:
    """Check that indexes can be taken along the requested axis"""
    check_has_axis(arr, axis)

    invalid_mask = np.logical_or(indexes >= arr.shape[axis], indexes < 0)

    if invalid_mask.any():
        raise NumpyEngineError(
            f"Expected take along axis {axis}, but got index {indexes[invalid_mask]} with size : {arr.shape[axis]}"
        )
