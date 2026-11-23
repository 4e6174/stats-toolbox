"""
Interface of the internal numpy engine: accepted and refused shapes, and shape checks.

The axis of the points is never guessed: a 1D grid accepts values of any shape, a grid (n_grid, m1, ..., mN)
requires values of shape exactly (n_values, m1, ..., mN).
"""

import numpy as np
import pytest

from stats_toolbox._numpy_engine.checks import broadcast_with_shape
from stats_toolbox._numpy_engine.fourier import (
    FourierGrid,
    fourier_transform,
    inverse_fourier_transform,
)
from stats_toolbox._numpy_engine.grid_search import (
    count_lower_grid_points,
    multi_dim_index_search,
    multi_dim_value_search,
)
from stats_toolbox._numpy_engine.integration import (
    cumulative_trapezoid,
    normalize_integral,
)
from stats_toolbox._numpy_engine.linear_interpolation import LinearInterpolator
from stats_toolbox.errors import BroadcastError, GridError, ShapeError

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
    with pytest.raises(ShapeError):
        multi_dim_index_search(_values(shape), GRID_3, make_checks=make_checks)
    with pytest.raises(ShapeError):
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
        with pytest.raises(ShapeError):
            interpolator(_values(shape))


@pytest.mark.parametrize("shape", SHAPES_ON_1D_GRID)
def test_interpolator_on_1d_grids_accepts_any_shape(shape):
    """With 1D grids, the interpolator accepts x of any shape and keeps it."""
    interpolator = LinearInterpolator(GRID_1D, 2 * GRID_1D)
    assert np.shape(interpolator(_values(shape))) == shape


# Repeated grid values: x grids sorted in non decreasing order, with nodes 0 and 1 repeated
REPEATED_1D = np.array([0.0, 0.0, 1.0, 1.0, 2.0])  # (5,)
REPEATED_2 = np.stack([REPEATED_1D, REPEATED_1D[::-1] * -1 + 2], axis=1)  # (5, 2)
Y_2 = np.arange(10.0).reshape(5, 2)


def test_interpolator_refuses_invalid_x_grids():
    """GridError for a repeated value without left_continuous, and for a decreasing or constant grid (no segment
    of non-zero width) with it."""
    with pytest.raises(GridError):
        LinearInterpolator(REPEATED_1D, Y_2[:, 0])
    for x_grid in (np.array([3.0, 2.0, 2.0, 0.0]), np.ones(4)):
        with pytest.raises(GridError):
            LinearInterpolator(x_grid, np.arange(4.0), left_continuous=True)


@pytest.mark.parametrize(
    "x_grid", [REPEATED_1D, REPEATED_2], ids=["shared", "per_element"]
)
def test_interpolator_with_repeated_values_on_batched_y_grid(x_grid):
    """Repeated values change no shape: x (n_values, 2) gives (n_values, 2), shared x grid included."""
    interpolator = LinearInterpolator(x_grid, Y_2, left_continuous=True)
    for shape in [(5, 2), (1, 2), (0, 2)]:
        assert interpolator(_values(shape)).shape == shape


# Fourier transforms


def test_fourier_grid_refuses_invalid_parameters():
    """A non positive step or fewer than 2 points raise."""
    for x0, dx, n in [(0.0, 0.0, 8), (0.0, np.array([1.0, -1.0]), 8), (0.0, 1.0, 1)]:
        with pytest.raises(GridError):
            FourierGrid(x0, dx, n)


@pytest.mark.parametrize("transform", [fourier_transform, inverse_fourier_transform])
def test_fourier_shapes(transform):
    """Axis 0 is the grid axis. The batch of the values broadcasts against the one of the grid."""
    for batch in [(), (3,), (2, 3)]:  # shared grid: any batch is kept
        assert transform(_values((N,) + batch), GRID).shape == (N,) + batch
    for batch, expected in [((3,), (3,)), ((1,), (3,)), ((2, 3), (2, 3))]:
        assert transform(_values((N,) + batch), GRID_BATCH).shape == (N,) + expected


@pytest.mark.parametrize("transform", [fourier_transform, inverse_fourier_transform])
def test_fourier_refuses_wrong_shapes(transform):
    """The grid axis is never guessed, and the batch must be compatible with the one of the grid."""
    for shape in [(), (N + 1,), (N + 1, 3)]:
        with pytest.raises(ShapeError):
            transform(_values(shape), GRID)
    for batch in [(2,), (4, 2)]:
        with pytest.raises(BroadcastError):
            transform(_values((N,) + batch), GRID_BATCH)


@pytest.mark.parametrize("transform", [fourier_transform, inverse_fourier_transform])
def test_fourier_outputs_are_complex(transform):
    """Both transforms return complex values, even for real inputs: the engine does not assume real functions."""
    assert np.iscomplexobj(transform(_values((N, 3)), GRID))


# Integration


@pytest.mark.parametrize(
    "x_grid, y_shape",
    [(GRID_1D, (11,)), (GRID_1D, (11, 3)), (GRID_1D, (11, 2, 3)), (GRID_3, (11, 3))],
    ids=["1d", "shared", "shared_2d", "per_element"],
)
def test_integration_keeps_the_shape_of_y(x_grid, y_shape):
    """The integrals have the shape of y, with a shared grid (n,) or a grid of the shape of y."""
    y = _values(y_shape)
    assert cumulative_trapezoid(y, x_grid).shape == y_shape
    assert normalize_integral(y, x_grid).shape == y_shape


def test_normalize_integral_refuses_non_positive_integrals():
    """An element with a zero or negative integral raises a GridError."""
    y = np.ones((11, 3))
    y[:, 1] = 0.0
    with pytest.raises(GridError):
        normalize_integral(y, GRID_1D)
    with pytest.raises(GridError):
        normalize_integral(-np.ones(11), GRID_1D)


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
    assert broadcast_with_shape((shape_x, shape_dist), ("", "")) == expected


def test_broadcast_with_shapes_error_case():
    """Incompatible shapes raise a BroadcastError, subclass of ValueError, naming both shapes."""
    with pytest.raises(BroadcastError) as info:
        broadcast_with_shape(((5,), (3,)), ("x", "y"))
    assert (
        str(info.value) == "Cannot broadcast together: x of shape (5,), y of shape (3,)"
    )
    assert isinstance(info.value, ValueError)
