"""
Values computed by stats_toolbox.convolution.arrays, checked on normal distributions: the sum of independent normals
is the normal of summed means and variances.

Only what convolve does not exercise is tested here: the choice of the summed axis. convolve sums along axis 1, on
shared or per-element grids, and its values are tested in test_convolution_computations.py.

The grids [-20, 20) with step 0.1 cover the mass and make the cf vanish at the Nyquist frequency: the errors are at
machine precision.
"""

import numpy as np

from stats_toolbox.convolution.arrays import (
    FourierGrid,
    convolve_cf_values,
    convolve_pdf_values,
)

MEANS = np.array([-1.0, 0.0, 2.0])
SCALES = np.array([0.5, 1.0, 1.5])
GRID = FourierGrid(-20.0, 0.1, 400)


def _normal_pdf(x, mean, scale):
    return np.exp(-0.5 * ((x - mean) / scale) ** 2) / (scale * np.sqrt(2 * np.pi))


def _normal_cf(t, mean, scale):
    return np.exp(1j * t * mean - 0.5 * (scale * t) ** 2)


def test_convolve_cf_values_is_the_product():
    """The cf of a sum is the product of the cf along the chosen axis, here the one of the normal of summed
    means and variances."""
    cf = _normal_cf(GRID.t[:, None], MEANS, SCALES)
    expected = _normal_cf(GRID.t, MEANS.sum(), np.sqrt((SCALES**2).sum()))
    np.testing.assert_allclose(convolve_cf_values(cf), expected, atol=1e-12)
    np.testing.assert_allclose(
        convolve_cf_values(cf[:, None, :2], axis=2), cf[:, None, 0] * cf[:, None, 1]
    )


def test_convolve_pdf_values_per_element_grid_with_trailing_variables():
    """Values (n, 3, 2) summed on the last axis take a grid of batch (3, 1): the summed axis has size 1 in the grid."""
    grid = FourierGrid(np.array([[-20.0], [-18.0], [-16.0]]), 0.1, 400)  # (400, 3, 1)
    means = np.array([[0.0, 1.0], [2.0, 3.0], [-1.0, 4.0]])
    pdf = _normal_pdf(grid.x, means, 1.0)  # (400, 3, 2)
    expected = _normal_pdf(grid.x[:, :, 0], means.sum(axis=1), np.sqrt(2.0))
    np.testing.assert_allclose(convolve_pdf_values(pdf, grid), expected, atol=1e-10)
