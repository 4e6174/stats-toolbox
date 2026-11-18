from typing import Literal

import numpy as np
from numpy.typing import NDArray

from stats_toolbox.typing import Shape


class NumpyEngineError(Exception):
    """Error raised by the checks of the numpy engine module."""


class BroadcastError(ValueError):
    """Error raised when an input cannot be broadcast with the shape of a distribution."""


def broadcast_with_shape(
    shape_x: Shape,
    shape_y: Shape,
    x_label: str = "x",
    y_label: str = "distribution",
) -> Shape:
    """Broadcast two shapes, following numpy rules.
    By default, consider the case of an input x with the shape of a distribution.

    Args:
        shape_x (Shape): Shape of the input
        shape_y (Shape): Shape of the distribution
        x_label (str): Name of the input, used in the error message
        y_label (str): Name of the distribution, used in the error message

    Returns:
        Shape: Broadcast shape

    Raises:
        BroadcastError: The shapes are not broadcastable
    """
    try:
        return np.broadcast_shapes(shape_x, shape_y)
    except ValueError as error:
        raise BroadcastError(
            f"Cannot broadcast {x_label} of shape {tuple(shape_x)} with {y_label} of shape {tuple(shape_y)}"
        ) from error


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


def _broadcast_shapes(shape_1: Shape, shape_2: Shape) -> Shape | None:
    """Broadcast two shapes together, or return None if they are not broadcastable"""
    try:
        return np.broadcast_shapes(shape_1, shape_2)
    except ValueError:
        return None


def check_shapes(
    shape_1: Shape,
    shape_2: Shape,
    mode: Literal["strict", "broadcast_to", "secondary_dims", "first_dim"] = "strict",
) -> None:
    """Check two array shapes are compatible

    Modes:
        strict: shapes are identical
        broadcast_to: shape_1 is broadcastable to shape_2, shape_2 being left unchanged
        secondary_dims: shapes are identical over all dimensions but the first
        first_dim: shapes have the same size along the first dimension
    """

    match mode:
        case "strict" if shape_1 != shape_2:
            raise NumpyEngineError(
                f"Expected arrays of same shapes but got {shape_1} and {shape_2}"
            )

        case "broadcast_to" if _broadcast_shapes(shape_1, shape_2) != tuple(shape_2):
            raise NumpyEngineError(
                f"Expected shape {shape_1} to be broadcastable to {shape_2}"
            )

        case "secondary_dims" if shape_1[1:] != shape_2[1:]:
            raise NumpyEngineError(
                f"Expected arrays of same shape over secondary dimensions, got {shape_1} and {shape_2}"
            )

        case "first_dim" if shape_1[:1] != shape_2[:1]:
            raise NumpyEngineError(
                f"Expected arrays of same size along the first dimension, got {shape_1} and {shape_2}"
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
