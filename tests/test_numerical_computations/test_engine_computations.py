"""
Values computed by the internal numpy engine: search results, interpolation, NaN propagation, Fourier transforms
and integration.
"""

import numpy as np
import pytest

from stats_toolbox._numpy_engine.fourier import (
    FourierGrid,
    fourier_transform,
    inverse_fourier_transform,
)
from stats_toolbox._numpy_engine.grid_search import (
    count_lower_grid_points,
    multi_dim_index_search,
)
from stats_toolbox._numpy_engine.integration import (
    cumulative_trapezoid,
    normalize_with_antiderivative,
    trapezoid_values,
)
from stats_toolbox._numpy_engine.kde import linear_binning
from stats_toolbox._numpy_engine.linear_interpolation import LinearInterpolator

GRID_1D = np.linspace(0.0, 10.0, 11)  # (11,)
GRID_3 = np.stack([GRID_1D, 2 * GRID_1D, GRID_1D + 1], axis=1)  # (11, 3)
OFFSETS = np.array([1.0, 2.0, 3.0])

# Non decreasing grids with repeated values, shape (6,) and (6, 2): nodes 0, 1 and 2 are repeated
GRID_REPEATED = np.array([0.0, 0.0, 1.0, 1.0, 2.0, 2.0])
GRID_REPEATED_2 = np.stack(
    [GRID_REPEATED, np.array([0.0, 1.0, 1.0, 1.0, 2.0, 3.0])], axis=1
)


def values(shape):
    """Values inside the grids, drawn from a seeded generator"""
    return np.random.default_rng(0).uniform(0.5, 9.5, size=shape)


def _affine_interpolator(x_grid):
    """y = 2 x + offset on each of the 3 elements: the interpolation is exact"""
    x_points = x_grid.reshape(x_grid.shape + (1,) * (2 - x_grid.ndim))
    y_grid = 2 * np.broadcast_to(x_points, GRID_3.shape) + OFFSETS
    return LinearInterpolator(x_grid, y_grid)


# Search tools


def test_index_searchvalues():
    """Each value gets the index of its segment in its own column, and values beyond the grid are flagged outside."""
    values = np.array([[2.3, 4.5, 1.5], [1.7, 3.4, 11.5]])
    results = multi_dim_index_search(values, GRID_3)
    np.testing.assert_array_equal(results.indexes, [[2, 2, 0], [1, 1, 9]])
    np.testing.assert_array_equal(
        results.outside_values, [[False, False, False], [False, False, True]]
    )


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("n_values", [2, 50])
@pytest.mark.parametrize(
    "grid", [GRID_3, GRID_1D[:, None]], ids=["per_element", "broadcast"]
)
def test_count_lower_grid_points(grid, n_values, side):
    """Both counting strategies (direct comparison and merged sort) give the brute-force count, on a grid per
    element or a grid (n_grid, 1) shared by the 3 columns. Grid points equal to a value are counted for "right" and
    not for "left"."""
    # Few values: direct comparison, many values: merged sort. The first value of each column is a grid point
    x = values((n_values, 3))
    x[0] = grid[4]
    compare = np.less if side == "left" else np.less_equal
    expected = compare(grid[None], x[:, None]).sum(axis=1)
    np.testing.assert_array_equal(count_lower_grid_points(x, grid, side=side), expected)


def test_index_search_side_and_segment_bounds():
    """With side "left", a value on a node falls on the segment ending there. The indexes are clipped to
    [first_segment, last_segment], one pair per element."""
    # Nodes 0, 0, 1, 2, 2 on the first element, 0, 1, 1, 2, 3 on the second
    grid = np.array([[0.0, 0.0, 1.0, 2.0, 2.0], [0.0, 1.0, 1.0, 2.0, 3.0]]).T
    values = np.array([[-1.0, -1.0], [0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [5.0, 5.0]])
    results = multi_dim_index_search(
        values,
        grid,
        side="left",
        first_segment=np.array([1, 0]),
        last_segment=np.array([2, 3]),
    )
    np.testing.assert_array_equal(
        results.indexes, [[1, 0], [1, 0], [1, 0], [2, 2], [2, 3]]
    )
    np.testing.assert_array_equal(
        results.outside_values,
        [[True, True], [False, False], [False, False], [False, False], [True, True]],
    )


# LinearInterpolator


@pytest.mark.parametrize("x_grid", [GRID_1D, GRID_3], ids=["shared", "per_element"])
def test_interpolator_is_exact_on_affine_functions(x_grid):
    """The interpolation of an affine function is exact, with a shared or a per-element x grid."""
    x = values((5, 3))
    np.testing.assert_allclose(_affine_interpolator(x_grid)(x), 2 * x + OFFSETS)


def test_interpolator_passes_through_grid_points():
    """On a non-linear function, the interpolation passes through the grid points, and is linear between them."""
    y_grid = np.sin(GRID_3)
    interpolator = LinearInterpolator(GRID_3, y_grid)
    # The last point is reached from the last segment, up to rounding
    np.testing.assert_allclose(interpolator(GRID_3), y_grid, rtol=0, atol=1e-15)
    middles = (GRID_3[1:] + GRID_3[:-1]) / 2
    np.testing.assert_allclose(
        interpolator(middles), (y_grid[1:] + y_grid[:-1]) / 2, rtol=0, atol=1e-15
    )


@pytest.mark.parametrize("n_values", [2, 50])
@pytest.mark.parametrize(
    "x_grid",
    [GRID_1D, np.stack([GRID_1D, GRID_1D + 1], axis=1)[:, :, None]],
    ids=["shared", "per_element"],
)
def test_interpolator_broadcasts_grid_axes_of_size_1(x_grid, n_values):
    """Grids (n_grid, 2, 1) interpolate values (n_values, 2, 3) exactly, each row sharing its grid over 3 columns."""
    offsets = np.array([1.0, -2.0])[:, None]  # (2, 1)
    x_points = x_grid if x_grid.ndim == 3 else x_grid[:, None, None]
    y_grid = 2 * np.broadcast_to(x_points, (GRID_1D.size, 2, 1)) + offsets
    x = values((n_values, 2, 3))
    res = LinearInterpolator(x_grid, y_grid)(x)
    assert res.shape == (n_values, 2, 3)
    np.testing.assert_allclose(res, 2 * x + offsets)


@pytest.mark.parametrize("shape", [(), (5,), (5, 3)])
def test_interpolator_on_1d_grids(shape):
    """1D grids interpolate values of any shape exactly, and keep their shape."""
    x = values(shape)
    res = LinearInterpolator(GRID_1D, 2 * GRID_1D)(x)
    assert np.shape(res) == shape
    np.testing.assert_allclose(res, 2 * x)


@pytest.mark.parametrize("outside", ["extrapolate", "fill", "clip"])
@pytest.mark.parametrize("n_values", [2, 50])
@pytest.mark.parametrize("x_grid", [GRID_1D, GRID_3], ids=["shared", "per_element"])
def test_interpolator_propagates_nan(x_grid, n_values, outside):
    """A NaN in x gives a NaN at the same position only, for every outside mode and both counting strategies."""
    x = values((n_values, 3))
    x[0, 1] = np.nan
    res = _affine_interpolator(x_grid)(x, outside=outside, fill_value=0.0)
    assert np.isnan(res[0, 1])
    assert np.isnan(res).sum() == 1


def test_left_continuous_interior_repetition():
    """With x_i = ... = x_j, the interpolation is y_i at x_i, leaves from y_j just above, and is linear on the
    other segments."""
    interpolator = LinearInterpolator(
        GRID_REPEATED, np.arange(6.0), left_continuous=True
    )
    # y = 0, 1, 2, 3, 4, 5 on the nodes 0, 0, 1, 1, 2, 2
    x = np.array([0.5, 1.0, 1.0 + 1e-9, 1.5])
    np.testing.assert_allclose(interpolator(x), [1.5, 2.0, 3.0, 3.5], atol=1e-8)


def test_left_continuous_edges_repetition():
    """A repeated minimum gives y_j, a repeated maximum the first occurrence, and both extrapolate on the extreme
    segments of non-zero width, so the extrapolation is finite."""
    x_grid = np.array([0.0, 0.0, 1.0, 2.0, 2.0])
    y_grid = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    interpolator = LinearInterpolator(x_grid, y_grid, left_continuous=True)
    # Slope 1 on [0, 1] and [1, 2], from (0, 1) on the left and from (1, 2) on the right
    x = np.array([-1.0, 0.0, 2.0, 3.0])
    np.testing.assert_allclose(interpolator(x), [0.0, 1.0, 3.0, 4.0])
    # Outside modes: the extreme values are the ones of the edges
    np.testing.assert_allclose(interpolator(x, outside="clip"), [1.0, 1.0, 3.0, 3.0])
    np.testing.assert_array_equal(
        interpolator(x, outside="fill", fill_value=-9.0), [-9.0, 1.0, 3.0, -9.0]
    )


@pytest.mark.parametrize("n_values", [2, 50])
def test_left_continuous_per_element_repetitions(n_values):
    """Elements with their own repeated points interpolate as they would alone: the segments of non-zero width
    used at the edges are found for each element."""
    y_grid = np.stack([np.arange(6.0), np.sin(np.arange(6.0))], axis=1)
    x = np.random.default_rng(0).uniform(-1.0, 4.0, size=(n_values, 2))
    x[0] = [0.0, 3.0]
    together = LinearInterpolator(GRID_REPEATED_2, y_grid, left_continuous=True)(x)
    for j in range(2):
        alone = LinearInterpolator(
            GRID_REPEATED_2[:, j], y_grid[:, j], left_continuous=True
        )(x[:, j])
        np.testing.assert_array_equal(together[:, j], alone)


# Fourier transforms, checked on normal distributions. The grid [-20, 20) with step 0.1 covers
# the mass and makes the cf vanish at the Nyquist frequency: the errors are at machine precision.

MEANS = np.array([-1.0, 0.0, 2.0])
SCALES = np.array([0.5, 1.0, 1.5])
GRIDS = [
    FourierGrid(-20.0, 0.1, 400),
    FourierGrid(MEANS - 20.0, 0.1, 400),
]  # shared, per element


def _normal_pdf(x, mean, scale):
    return np.exp(-0.5 * ((x - mean) / scale) ** 2) / (scale * np.sqrt(2 * np.pi))


def _normal_cf(t, mean, scale):
    return np.exp(1j * t * mean - 0.5 * (scale * t) ** 2)


def _on_batch(a, grid):
    """Add the batch axis of the 3 normals to a grid array (n,), if the grid has none"""
    return a if grid.batch_shape else a[:, None]


@pytest.mark.parametrize("grid", GRIDS, ids=["shared", "per_element"])
def test_fourier_on_normal_distributions(grid):
    """The transform of a normal density is its cf and the inverse transform of the cf is the density, the two
    transforms being inverse of each other."""
    x, t = _on_batch(grid.x, grid), _on_batch(grid.t, grid)
    pdf, cf = _normal_pdf(x, MEANS, SCALES), _normal_cf(t, MEANS, SCALES)
    np.testing.assert_allclose(inverse_fourier_transform(cf, grid), pdf, atol=1e-10)
    np.testing.assert_allclose(fourier_transform(pdf, grid), cf, atol=1e-10)
    np.testing.assert_allclose(
        inverse_fourier_transform(fourier_transform(pdf, grid), grid), pdf, atol=1e-12
    )


def test_fourier_on_complex_function():
    """A gaussian modulated by e^{iwx} is complex: its transform is the gaussian transform shifted by w, and the
    inverse transform recovers the function with its imaginary part."""
    grid, w = GRIDS[0], 3.0
    f = _normal_pdf(grid.x, 0.0, 1.0) * np.exp(1j * w * grid.x)
    np.testing.assert_allclose(
        fourier_transform(f, grid), _normal_cf(grid.t + w, 0.0, 1.0), atol=1e-10
    )
    np.testing.assert_allclose(
        inverse_fourier_transform(fourier_transform(f, grid), grid), f, atol=1e-12
    )


# Linear binning


def test_linear_binning_keeps_mass_and_mean():
    """The weights of each element sum to 1, and their mean on the grid is the mean of the samples."""
    samples = np.random.default_rng(0).uniform(1.0, 9.0, (100, 3))
    x0, dx, n = np.array([0.0, 0.5, 1.0]), np.array([0.1, 0.2, 0.05]), 200
    weights = linear_binning(samples, x0, dx, n)
    assert weights.shape == (n, 3)
    np.testing.assert_allclose(weights.sum(axis=0), 1, rtol=1e-14)
    x = x0 + dx * np.arange(n)[:, None]
    np.testing.assert_allclose(
        (weights * x).sum(axis=0), samples.mean(axis=0), rtol=1e-12
    )


# Integration


@pytest.mark.parametrize("x_grid", [GRID_1D, GRID_3], ids=["shared", "per_element"])
def test_cumulative_trapezoid_is_exact_on_affine_functions(x_grid):
    """The integral of y = 2 x + offset from the first grid point is x^2 + offset * x, minus its value at the start."""
    x = np.broadcast_to(
        x_grid.reshape(x_grid.shape + (1,) * (2 - x_grid.ndim)), GRID_3.shape
    )
    primitive = x**2 + OFFSETS * x
    np.testing.assert_allclose(
        cumulative_trapezoid(2 * x + OFFSETS, x_grid), primitive - primitive[0]
    )


def test_trapezoid_values_sum_to_the_trapezoidal_integral():
    """On a regular grid of step dx, dx * sum(trapezoid_values(y)) is the trapezoidal integral of y, also when all
    the mass sits on an end point, where a plain sum counts it twice as much."""
    dx = GRID_1D[1] - GRID_1D[0]
    y = values((11, 3))
    np.testing.assert_allclose(
        dx * trapezoid_values(y).sum(axis=0), cumulative_trapezoid(y, GRID_1D)[-1]
    )
    peak = np.zeros((11, 3))
    peak[-1] = 1.0 / dx  # a peak of height 1 / dx on the last point
    np.testing.assert_allclose(dx * trapezoid_values(peak).sum(axis=0), 0.5)


@pytest.mark.parametrize("x_grid", [GRID_1D, GRID_3], ids=["shared", "per_element"])
def test_normalize_with_antiderivative(x_grid):
    """Normalization divides each element by a single factor, so that its integral is 1, and the antiderivative
    is the one of the normalized values, from 0 to exactly 1."""
    y = values((11, 3))
    normalized, antiderivative = normalize_with_antiderivative(y, x_grid)
    np.testing.assert_allclose(cumulative_trapezoid(normalized, x_grid), antiderivative)
    np.testing.assert_array_equal(antiderivative[0], 0.0)
    np.testing.assert_array_equal(antiderivative[-1], 1.0)
    # One factor per element, the same at every grid point
    factors = normalized / y
    np.testing.assert_allclose(factors, np.broadcast_to(factors[0], y.shape))
