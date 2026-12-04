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
    normalize_with_antiderivative,
    trapezoid_values,
)
from stats_toolbox._numpy_engine.linear_interpolation import LinearInterpolator
from stats_toolbox.errors import BroadcastError, GridError, ShapeError

GRID_1D = np.linspace(0.0, 10.0, 11)  # (11,)
GRID_3 = np.stack([GRID_1D, 2 * GRID_1D, GRID_1D + 1], axis=1)  # (11, 3)


def values(shape):
    """Values inside the grids, drawn from a seeded generator"""
    return np.random.default_rng(0).uniform(0.5, 9.5, size=shape)


SHAPES_ON_1D_GRID = [(), (5,), (5, 3)]
ACCEPTED_ON_GRID_3 = [(5, 3), (1, 3), (0, 3)]
REFUSED_ON_GRID_3 = [(3,), (), (5, 1), (2, 5, 3)]


N = 16
GRID = FourierGrid(-4.0, 0.5, N)  # shared grid
GRID_BATCH = FourierGrid(
    np.array([-4.0, -3.0, -2.0]), 0.5, N
)  # one grid per element, batch (3,)


def _indexes(shape):
    return np.random.default_rng(0).integers(0, 10, size=shape)


# Search tools


@pytest.mark.parametrize("shape", SHAPES_ON_1D_GRID)
def test_search_on_1d_grid_accepts_any_shape(shape):
    """On a 1D grid, the index and value searches accept values of any shape and keep it."""
    results = multi_dim_index_search(values(shape), GRID_1D)
    assert results.indexes.shape == shape
    assert results.outside_values.shape == shape
    assert multi_dim_value_search(_indexes(shape), GRID_1D).shape == shape


@pytest.mark.parametrize("shape", ACCEPTED_ON_GRID_3)
def test_search_on_batched_grid_accepts_points_axis(shape):
    """On a grid (n_grid, 3), the searches accept values (n_values, 3), including n_values = 0 or 1."""
    results = multi_dim_index_search(values(shape), GRID_3)
    assert results.indexes.shape == shape
    assert results.outside_values.shape == shape
    assert multi_dim_value_search(_indexes(shape), GRID_3).shape == shape


@pytest.mark.parametrize("make_checks", [False, True])
@pytest.mark.parametrize("shape", REFUSED_ON_GRID_3)
def test_search_on_batched_grid_refuses_other_shapes(shape, make_checks):
    """On a grid (n_grid, 3), any other shape of values raises, even with make_checks=False."""
    with pytest.raises(ShapeError):
        multi_dim_index_search(values(shape), GRID_3, make_checks=make_checks)
    with pytest.raises(ShapeError):
        multi_dim_value_search(_indexes(shape), GRID_3, make_checks=make_checks)


def test_count_lower_grid_points_emptyvalues():
    """Counting on a per-element grid with no values gives an empty int64 array."""
    res = count_lower_grid_points(np.zeros((0, 3)), GRID_3)
    assert res.shape == (0, 3)
    assert res.dtype == np.int64


# LinearInterpolator


def _with_repeated_node(grid):
    """Copy of a grid whose node 5 repeats node 4: non decreasing, valid with left_continuous only"""
    repeated = grid.copy()
    repeated[5] = repeated[4]
    return repeated


REPEATED_1D = _with_repeated_node(GRID_1D)  # (11,)
REPEATED_3 = _with_repeated_node(GRID_3)  # (11, 3)


@pytest.mark.parametrize("make_checks", [False, True])
@pytest.mark.parametrize(
    ("x_grid", "left_continuous"),
    [(GRID_1D, False), (GRID_3, False), (REPEATED_1D, True), (REPEATED_3, True)],
    ids=["shared", "per_element", "shared_repeated", "per_element_repeated"],
)
def test_interpolator_on_batched_y_grid(x_grid, left_continuous, make_checks):
    """With a y grid (n_grid, 3), x must have the shape (n_values, 3), even when the x grid is shared, with or
    without repeated values."""
    interpolator = LinearInterpolator(
        x_grid, GRID_3, left_continuous=left_continuous, make_checks=make_checks
    )
    for shape in ACCEPTED_ON_GRID_3:
        assert interpolator(values(shape)).shape == shape
    for shape in REFUSED_ON_GRID_3:
        # A shared x grid does not relax the contract: the y grid sets the shape of x
        with pytest.raises(ShapeError):
            interpolator(values(shape))


def test_interpolator_refuses_invalid_x_grids():
    """GridError for a repeated value without left_continuous, and for a decreasing or constant grid (no segment
    of non-zero width) with it."""
    with pytest.raises(GridError):
        LinearInterpolator(REPEATED_1D, GRID_1D)
    for x_grid in (np.array([3.0, 2.0, 2.0, 0.0]), np.ones(4)):
        with pytest.raises(GridError):
            LinearInterpolator(x_grid, np.arange(4.0), left_continuous=True)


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
        assert transform(values((N,) + batch), GRID).shape == (N,) + batch
    for batch, expected in [((3,), (3,)), ((1,), (3,)), ((2, 3), (2, 3))]:
        assert transform(values((N,) + batch), GRID_BATCH).shape == (N,) + expected


@pytest.mark.parametrize("transform", [fourier_transform, inverse_fourier_transform])
def test_fourier_refuses_wrong_shapes(transform):
    """The grid axis is never guessed, and the batch must be compatible with the one of the grid."""
    for shape in [(), (N + 1,), (N + 1, 3)]:
        with pytest.raises(ShapeError):
            transform(values(shape), GRID)
    for batch in [(2,), (4, 2)]:
        with pytest.raises(BroadcastError):
            transform(values((N,) + batch), GRID_BATCH)


@pytest.mark.parametrize("transform", [fourier_transform, inverse_fourier_transform])
def test_fourier_outputs_are_complex(transform):
    """Both transforms return complex values, even for real inputs: the engine does not assume real functions."""
    assert np.iscomplexobj(transform(values((N, 3)), GRID))


# Integration


@pytest.mark.parametrize(
    "x_grid, y_shape",
    [(GRID_1D, (11,)), (GRID_1D, (11, 3)), (GRID_1D, (11, 2, 3)), (GRID_3, (11, 3))],
    ids=["1d", "shared", "shared_2d", "per_element"],
)
def test_integration_keeps_the_shape_of_y(x_grid, y_shape):
    """The integrals have the shape of y, with a shared grid (n,) or a grid of the shape of y."""
    y = values(y_shape)
    assert cumulative_trapezoid(y, x_grid).shape == y_shape
    normalized, antiderivative = normalize_with_antiderivative(y, x_grid)
    assert normalized.shape == antiderivative.shape == y_shape


def test_trapezoid_values_returns_a_copy_of_the_shape_of_y():
    """The weighted values have the shape of y, complex values included, and y is not modified."""
    for y in (values((11,)), values((11, 3)), values((11, 2, 3)) * (1 + 1j)):
        before = y.copy()
        weighted = trapezoid_values(y)
        assert weighted.shape == y.shape
        np.testing.assert_array_equal(y, before)
        np.testing.assert_array_equal(weighted[1:-1], y[1:-1])
        np.testing.assert_array_equal(weighted[0], y[0] / 2)
        np.testing.assert_array_equal(weighted[-1], y[-1] / 2)


def test_normalize_with_antiderivative_refuses_non_positive_integrals():
    """An element with a zero or negative integral raises a GridError."""
    y = np.ones((11, 3))
    y[:, 1] = 0.0
    with pytest.raises(GridError):
        normalize_with_antiderivative(y, GRID_1D)
    with pytest.raises(GridError):
        normalize_with_antiderivative(-np.ones(11), GRID_1D)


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
