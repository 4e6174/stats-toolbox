"""
Values computed by convolve, against sums of independent variables known in closed form:
- Normal(m1, s1) + Normal(m2, s2) = Normal(m1 + m2, sqrt(s1^2 + s2^2));
- Exponential(theta) + Exponential(theta) + Gamma(2, theta) = Gamma(4, theta).

The values are compared at the grid points, where they do not depend on the linear interpolation of the result.
"""

import numpy as np
import pytest

from stats_toolbox.convolution import FourierGrid, convolve
from stats_toolbox.distribution import Exponential, Gamma, Normal

# Covers [-20, 61.9]: the mass of the sums, and makes their cf vanish at the Nyquist frequency pi / 0.02
GRID = FourierGrid(-20.0, 0.02, 4096)
FREQUENCIES = np.fft.fftshift(GRID.t)  # grid frequencies, sorted

NORMALS = [Normal(2.0, 1.0), Normal(-1.0, 0.5)]
NORMAL_SUM = Normal(1.0, np.sqrt(1.25))
GAMMAS = [Exponential(1.5), Exponential(1.5), Gamma(2.0, 1.5)]
GAMMA_SUM = Gamma(4.0, 1.5)

# The cdf is the integral of the pdf by the trapezoidal rule: error ~dx^2 * max|f'| / 12 * width, measured 6.5e-6
CDF_ATOL = 1e-5


@pytest.mark.parametrize("via", ["cf", "pdf"])
def test_sum_of_normals(via):
    """The sum of normals is the normal of summed means and variances, at machine precision on the pdf and the cf."""
    total = convolve(NORMALS, GRID, via=via)
    np.testing.assert_allclose(total.pdf(GRID.x), NORMAL_SUM.pdf(GRID.x), atol=1e-12)
    np.testing.assert_allclose(total.cdf(GRID.x), NORMAL_SUM.cdf(GRID.x), atol=CDF_ATOL)
    np.testing.assert_allclose(
        total.cf(FREQUENCIES), NORMAL_SUM.cf(FREQUENCIES), atol=1e-12
    )


def test_sum_of_gammas_via_cf():
    """The sum of gammas of same scale is the gamma of summed shapes, from the cf of discontinuous densities."""
    total = convolve(GAMMAS, GRID, via="cf")
    # The pdf of Gamma(4) is smooth up to its second derivative at 0: aliasing error measured 2.3e-9
    np.testing.assert_allclose(total.pdf(GRID.x), GAMMA_SUM.pdf(GRID.x), atol=1e-8)
    np.testing.assert_allclose(total.cdf(GRID.x), GAMMA_SUM.cdf(GRID.x), atol=CDF_ATOL)
    np.testing.assert_allclose(
        total.cf(FREQUENCIES), GAMMA_SUM.cf(FREQUENCIES), atol=1e-12
    )


def test_sum_of_gammas_via_pdf():
    """From the densities, the sum of gammas is less accurate, but within an error of the order of the grid step."""
    total = convolve(GAMMAS, GRID, via="pdf")
    # The densities of the Exponential jump at 0, where they are sampled at their full value instead of half: an
    # extra mass ~dx / (2 * mean) per Exponential, errors measured 1.2e-3 on the pdf and 3e-3 on the cdf
    np.testing.assert_allclose(total.pdf(GRID.x), GAMMA_SUM.pdf(GRID.x), atol=5e-3)
    np.testing.assert_allclose(total.cdf(GRID.x), GAMMA_SUM.cdf(GRID.x), atol=5e-3)


@pytest.mark.parametrize("via", ["cf", "pdf"])
def test_pdf_is_normalized(via):
    """The pdf is non-negative and integrates to 1 on the grid: the cdf goes from 0 to 1."""
    total = convolve(GAMMAS, GRID, via=via)
    assert (total.pdf(GRID.x) >= 0).all()
    assert total.cdf(GRID.x[0]) == 0.0
    np.testing.assert_allclose(total.cdf(GRID.x[-1]), 1.0, rtol=0, atol=1e-12)


def test_moments_are_exact_sums():
    """The mean and the variance of the sum are the sums of the moments, exactly."""
    total = convolve(GAMMAS, GRID)
    assert total.mean == GAMMA_SUM.mean
    assert total.var == GAMMA_SUM.var


@pytest.mark.parametrize("via", ["cf", "pdf"])
@pytest.mark.parametrize(
    "x0, dx",
    [
        (np.array([-20.0, -10.0, 10.0]), 0.02),
        (-20.0, np.array([0.02, 0.025, 0.03])),
    ],
    ids=["x0", "dx"],
)
def test_per_element_grid(x0, dx, via):
    """With a grid per element, each element is computed on its own grid. With x0 alone, the frequencies are
    shared by the elements."""
    grid = FourierGrid(x0, dx, 4096)
    # Each grid covers the two densities of its element, required with via="pdf", and their sum
    means_1, means_2 = np.array([0.0, 5.0, 30.0]), np.array([1.0, 2.0, 25.0])
    total = convolve([Normal(means_1, 1.0), Normal(means_2, 1.0)], grid, via=via)
    expected = Normal(means_1 + means_2, np.sqrt(2.0))
    x = np.broadcast_to(grid.x, (4096, 3))
    np.testing.assert_allclose(total.pdf(x), expected.pdf(x), atol=1e-12)


# Noise floor


def test_icdf_bounds_are_the_effective_support():
    """icdf(0) and icdf(1) are the bounds of the support of the density that survives the noise floor."""
    total = convolve(NORMALS, GRID)
    lower, upper = total.icdf(0.0), total.icdf(1.0)
    assert GRID.x[0] < lower < NORMAL_SUM.icdf(1e-12) + 1.0
    assert NORMAL_SUM.icdf(1 - 1e-12) - 1.0 < upper < GRID.x[-1]
    assert total.pdf(lower - 10 * GRID.dx) == 0.0
