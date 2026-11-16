"""
Interface of the numpy engine: accepted and refused shapes, and shape checks.

The axis of the points is never guessed: a 1D grid accepts values of any shape, a grid (n_grid, m1, ..., mN)
requires values of shape exactly (n_values, m1, ..., mN).
"""

import numpy as np
import pytest

from stats_toolbox.numpy_engine.checks import (
    BroadcastError,
    NumpyEngineError,
    broadcast_with_shape,
)
from stats_toolbox.numpy_engine.convolution import (
    convolve_cf_values,
    convolve_pdf_values,
)
from stats_toolbox.numpy_engine.fourier import FourierGrid, cf_to_pdf, pdf_to_cf
from stats_toolbox.numpy_engine.linear_interpolation import LinearInterpolator
from stats_toolbox.numpy_engine.utils import (
    count_lower_grid_points,
    multi_dim_index_search,
    multi_dim_value_search,
)

GRID_1D = np.linspace(0.0, 10.0, 11)  # (11,)
GRID_3 = np.stack([GRID_1D, 2 * GRID_1D, GRID_1D + 1], axis=1)  # (11, 3)

SHAPES_ON_1D_GRID = [(), (5,), (5, 3)]
ACCEPTED_ON_GRID_3 = [(5, 3), (1, 3), (0, 3)]
REFUSED_ON_GRID_3 = [(3,), (), (5, 1), (2, 5, 3)]


N = 16
GRID = FourierGrid(-4.0, 0.5, N)  # shared grid
GRID_BATCH = FourierGrid(
    np.array([-4.0, -3.0, -2.0]), 0.5, N
)  # one grid per element, batch (3,)


def _values(shape):
    return np.random.default_rng(0).uniform(0.5, 9.5, size=shape)


def _indexes(shape):
    return np.random.default_rng(0).integers(0, 10, size=shape)


# Search tools


@pytest.mark.parametrize("shape", SHAPES_ON_1D_GRID)
def test_search_on_1d_grid_accepts_any_shape(shape):
    """On a 1D grid, the index and value searches accept values of any shape and keep it."""
    results = multi_dim_index_search(_values(shape), GRID_1D)
    assert results.indexes.shape == shape
    assert results.outside_values.shape == shape
    assert multi_dim_value_search(_indexes(shape), GRID_1D).shape == shape


@pytest.mark.parametrize("shape", ACCEPTED_ON_GRID_3)
def test_search_on_batched_grid_accepts_points_axis(shape):
    """On a grid (n_grid, 3), the searches accept values (n_values, 3), including n_values = 0 or 1."""
    results = multi_dim_index_search(_values(shape), GRID_3)
    assert results.indexes.shape == shape
    assert results.outside_values.shape == shape
    assert multi_dim_value_search(_indexes(shape), GRID_3).shape == shape


@pytest.mark.parametrize("make_checks", [False, True])
@pytest.mark.parametrize("shape", REFUSED_ON_GRID_3)
def test_search_on_batched_grid_refuses_other_shapes(shape, make_checks):
    """On a grid (n_grid, 3), any other shape of values raises, even with make_checks=False."""
    with pytest.raises(NumpyEngineError):
        multi_dim_index_search(_values(shape), GRID_3, make_checks=make_checks)
    with pytest.raises(NumpyEngineError):
        multi_dim_value_search(_indexes(shape), GRID_3, make_checks=make_checks)


def test_count_lower_grid_points_empty_values():
    """Counting on a per-element grid with no values gives an empty int64 array."""
    res = count_lower_grid_points(np.zeros((0, 3)), GRID_3)
    assert res.shape == (0, 3)
    assert res.dtype == np.int64


# LinearInterpolator


@pytest.mark.parametrize("make_checks", [False, True])
@pytest.mark.parametrize("x_grid", [GRID_1D, GRID_3], ids=["shared", "per_element"])
def test_interpolator_on_batched_y_grid(x_grid, make_checks):
    """With a y grid (n_grid, 3), x must have the shape (n_values, 3), even when the x grid is shared."""
    interpolator = LinearInterpolator(x_grid, GRID_3, make_checks=make_checks)
    for shape in ACCEPTED_ON_GRID_3:
        assert interpolator(_values(shape)).shape == shape
    for shape in REFUSED_ON_GRID_3:
        # A shared x grid does not relax the contract: the y grid sets the shape of x
        with pytest.raises(NumpyEngineError):
            interpolator(_values(shape))


@pytest.mark.parametrize("shape", SHAPES_ON_1D_GRID)
def test_interpolator_on_1d_grids_accepts_any_shape(shape):
    """With 1D grids, the interpolator accepts x of any shape and keeps it."""
    interpolator = LinearInterpolator(GRID_1D, 2 * GRID_1D)
    assert np.shape(interpolator(_values(shape))) == shape


# Fourier transforms


def test_fourier_grid_refuses_invalid_parameters():
    """A non positive step or fewer than 2 points raise."""
    for x0, dx, n in [(0.0, 0.0, 8), (0.0, np.array([1.0, -1.0]), 8), (0.0, 1.0, 1)]:
        with pytest.raises(ValueError):
            FourierGrid(x0, dx, n)


@pytest.mark.parametrize("transform", [cf_to_pdf, pdf_to_cf])
def test_fourier_shapes(transform):
    """Axis 0 is the grid axis. The batch of the values broadcasts against the one of the grid."""
    for batch in [(), (3,), (2, 3)]:  # shared grid: any batch is kept
        assert transform(_values((N,) + batch), GRID).shape == (N,) + batch
    for batch, expected in [((3,), (3,)), ((1,), (3,)), ((2, 3), (2, 3))]:
        assert transform(_values((N,) + batch), GRID_BATCH).shape == (N,) + expected


@pytest.mark.parametrize("transform", [cf_to_pdf, pdf_to_cf])
def test_fourier_refuses_wrong_shapes(transform):
    """The grid axis is never guessed, and the batch must be compatible with the one of the grid."""
    for shape in [(), (N + 1,), (N + 1, 3)]:
        with pytest.raises(ValueError):
            transform(_values(shape), GRID)
    for batch in [(2,), (4, 2)]:
        with pytest.raises(ValueError):
            transform(_values((N,) + batch), GRID_BATCH)


# Convolution


@pytest.mark.parametrize("axis, expected", [(-1, (N, 2)), (1, (N, 4))])
def test_convolve_removes_the_summed_axis(axis, expected):
    """The summed batch axis is removed, the grid axis and the other batch axes are kept."""
    values = _values((N, 2, 4))
    assert convolve_cf_values(values, axis=axis).shape == expected
    assert convolve_pdf_values(values, GRID, axis=axis).shape == expected


@pytest.mark.parametrize("axis", [0, 3, -4])
def test_convolve_refuses_grid_axis_and_out_of_bounds(axis):
    """Axis 0 is the grid axis and cannot be summed, and an axis out of bounds raises."""
    with pytest.raises(ValueError):
        convolve_cf_values(_values((N, 2, 4)), axis=axis)
    with pytest.raises(ValueError):
        convolve_pdf_values(_values((N, 2, 4)), GRID, axis=axis)


def test_convolve_pdf_values_grid_batch_is_aligned_on_the_values():
    """The grid batch is aligned on the values, summed axis included: (3, 1) is accepted for (n, 3, 4) summed on
    the last axis, but the grid cannot differ from one summed variable to another."""
    grid = FourierGrid(np.array([[-4.0], [-3.0], [-2.0]]), 0.5, N)
    assert convolve_pdf_values(_values((N, 3, 4)), grid).shape == (N, 3)
    with pytest.raises(ValueError):
        convolve_pdf_values(_values((N, 3, 4)), FourierGrid(np.zeros((3, 4)), 0.5, N))


# Broadcast check


@pytest.mark.parametrize(
    "shape_x, shape_dist, expected",
    [
        ((), (), ()),
        ((), (3,), (3,)),
        ((5, 1), (3,), (5, 3)),
        ((2, 5, 1, 1), (3, 4), (2, 5, 3, 4)),
        ((0, 3), (3,), (0, 3)),
    ],
)
def test_broadcast_with_shape(shape_x, shape_dist, expected):
    """broadcast_with_shape returns the numpy broadcast shape of compatible shapes."""
    assert broadcast_with_shape(shape_x, shape_dist) == expected


def test_broadcast_error_names_both_shapes():
    """Incompatible shapes raise a BroadcastError, subclass of ValueError, naming both shapes."""
    with pytest.raises(BroadcastError) as info:
        broadcast_with_shape((5,), (3,))
    assert (
        str(info.value)
        == "Cannot broadcast x of shape (5,) with distribution of shape (3,)"
    )
    assert isinstance(info.value, ValueError)


def test_broadcast_error_custom_labels():
    """The labels of the error message can be customized."""
    with pytest.raises(
        BroadcastError, match="bounds of shape \\(2,\\) with baseline of shape \\(3,\\)"
    ):
        broadcast_with_shape((2,), (3,), x_label="bounds", dist_label="baseline")
