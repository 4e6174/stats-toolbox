"""
Values computed by the numpy engine: search results, interpolation, NaN propagation, Fourier transforms
and convolution.
"""

import numpy as np
import pytest

from stats_toolbox.numpy_engine.convolution import (
    convolve_cf_values,
    convolve_pdf_values,
)
from stats_toolbox.numpy_engine.fourier import FourierGrid, cf_to_pdf, pdf_to_cf
from stats_toolbox.numpy_engine.linear_interpolation import LinearInterpolator
from stats_toolbox.numpy_engine.utils import (
    count_lower_grid_points,
    multi_dim_index_search,
)

GRID_1D = np.linspace(0.0, 10.0, 11)  # (11,)
GRID_3 = np.stack([GRID_1D, 2 * GRID_1D, GRID_1D + 1], axis=1)  # (11, 3)
OFFSETS = np.array([1.0, 2.0, 3.0])


def _values(shape):
    return np.random.default_rng(0).uniform(0.5, 9.5, size=shape)


def _affine_interpolator(x_grid):
    """y = 2 x + offset on each of the 3 elements: the interpolation is exact"""
    x_points = x_grid.reshape(x_grid.shape + (1,) * (2 - x_grid.ndim))
    y_grid = 2 * np.broadcast_to(x_points, GRID_3.shape) + OFFSETS
    return LinearInterpolator(x_grid, y_grid)


# Search tools


def test_index_search_values():
    """Each value gets the index of its segment in its own column, and values beyond the grid are flagged outside."""
    values = np.array([[2.3, 4.5, 1.5], [1.7, 3.4, 11.5]])
    results = multi_dim_index_search(values, GRID_3)
    np.testing.assert_array_equal(results.indexes, [[2, 2, 0], [1, 1, 9]])
    np.testing.assert_array_equal(
        results.outside_values, [[False, False, False], [False, False, True]]
    )


@pytest.mark.parametrize("n_values", [2, 50])
def test_count_lower_grid_points_both_strategies(n_values):
    """Both counting strategies (direct comparison and merged sort) give the brute-force count, grid points equal
    to a value included."""
    # Few values: direct comparison, many values: merged sort. The first value of each column is a grid point
    values = _values((n_values, 3))
    values[0] = GRID_3[4]
    expected = (GRID_3[None] <= values[:, None]).sum(axis=1)
    np.testing.assert_array_equal(count_lower_grid_points(values, GRID_3), expected)


@pytest.mark.parametrize("n_values", [2, 50])
def test_count_lower_grid_points_broadcast_grid(n_values):
    """A grid (n_grid, 1) is shared by the 3 columns of values (n_values, 3), with both counting strategies."""
    grid = GRID_1D[:, None]
    values = _values((n_values, 3))
    values[0] = GRID_1D[[2, 5, 7]]
    expected = (grid[None] <= values[:, None]).sum(axis=1)
    np.testing.assert_array_equal(count_lower_grid_points(values, grid), expected)


# LinearInterpolator


@pytest.mark.parametrize("x_grid", [GRID_1D, GRID_3], ids=["shared", "per_element"])
def test_interpolator_is_exact_on_affine_functions(x_grid):
    """The interpolation of an affine function is exact, with a shared or a per-element x grid."""
    x = _values((5, 3))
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
    x = _values((n_values, 2, 3))
    res = LinearInterpolator(x_grid, y_grid)(x)
    assert res.shape == (n_values, 2, 3)
    np.testing.assert_allclose(res, 2 * x + offsets)


@pytest.mark.parametrize("shape", [(), (5,), (5, 3)])
def test_interpolator_on_1d_grids(shape):
    """1D grids interpolate values of any shape exactly."""
    x = _values(shape)
    np.testing.assert_allclose(LinearInterpolator(GRID_1D, 2 * GRID_1D)(x), 2 * x)


@pytest.mark.parametrize("outside", ["extrapolate", "fill", "clip"])
@pytest.mark.parametrize("n_values", [2, 50])
@pytest.mark.parametrize("x_grid", [GRID_1D, GRID_3], ids=["shared", "per_element"])
def test_interpolator_propagates_nan(x_grid, n_values, outside):
    """A NaN in x gives a NaN at the same position only, for every outside mode and both counting strategies."""
    x = _values((n_values, 3))
    x[0, 1] = np.nan
    res = _affine_interpolator(x_grid)(x, outside=outside, fill_value=0.0)
    assert np.isnan(res[0, 1])
    assert np.isnan(res).sum() == 1


# Fourier transforms and convolution, checked on normal distributions. The grid [-20, 20) with step 0.1 covers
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
    """cf_to_pdf and pdf_to_cf recover the density and the cf of normals, and are inverse of each other."""
    x, t = _on_batch(grid.x, grid), _on_batch(grid.t, grid)
    pdf, cf = _normal_pdf(x, MEANS, SCALES), _normal_cf(t, MEANS, SCALES)
    np.testing.assert_allclose(cf_to_pdf(cf, grid), pdf, atol=1e-10)
    np.testing.assert_allclose(pdf_to_cf(pdf, grid), cf, atol=1e-10)
    np.testing.assert_allclose(cf_to_pdf(pdf_to_cf(pdf, grid), grid), pdf, atol=1e-12)


def test_convolve_cf_values_is_the_product():
    """The cf of a sum is the product of the cf along the chosen axis, here the one of the normal of summed
    means and variances."""
    cf = _normal_cf(GRIDS[0].t[:, None], MEANS, SCALES)
    expected = _normal_cf(GRIDS[0].t, MEANS.sum(), np.sqrt((SCALES**2).sum()))
    np.testing.assert_allclose(convolve_cf_values(cf), expected, atol=1e-12)
    np.testing.assert_allclose(
        convolve_cf_values(cf[:, None, :2], axis=2), cf[:, None, 0] * cf[:, None, 1]
    )


def test_convolve_pdf_values_of_normals():
    """The convolution of normal densities is the normal density of summed means and variances."""
    grid = GRIDS[0]
    pdf = _normal_pdf(grid.x[:, None], MEANS, SCALES)
    expected = _normal_pdf(grid.x, MEANS.sum(), np.sqrt((SCALES**2).sum()))
    np.testing.assert_allclose(convolve_pdf_values(pdf, grid), expected, atol=1e-10)


def test_convolve_pdf_values_per_element_grid():
    """With a grid per element, each element sums its own normals on its own grid. The batch of the grid is aligned
    on the right, so the variables axis must be on its left: values (n, 2, 3)."""
    grid = FourierGrid(np.array([-20.0, -18.0, -16.0]), 0.1, 400)  # covers the sums
    means = np.array([[0.0, 2.0, -1.0], [1.0, 3.0, 4.0]])
    pdf = _normal_pdf(grid.x[:, None, :], means, 1.0)
    expected = _normal_pdf(grid.x, means.sum(axis=0), np.sqrt(2.0))
    np.testing.assert_allclose(
        convolve_pdf_values(pdf, grid, axis=1), expected, atol=1e-10
    )


def test_convolve_pdf_values_per_element_grid_with_trailing_variables():
    """Values (n, 3, 2) summed on the last axis take a grid of batch (3, 1): the summed axis has size 1 in the grid."""
    grid = FourierGrid(np.array([[-20.0], [-18.0], [-16.0]]), 0.1, 400)  # (400, 3, 1)
    means = np.array([[0.0, 1.0], [2.0, 3.0], [-1.0, 4.0]])
    pdf = _normal_pdf(grid.x, means, 1.0)  # (400, 3, 2)
    expected = _normal_pdf(grid.x[:, :, 0], means.sum(axis=1), np.sqrt(2.0))
    np.testing.assert_allclose(convolve_pdf_values(pdf, grid), expected, atol=1e-10)
