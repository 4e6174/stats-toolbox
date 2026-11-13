"""Properties and reference values proper to one parametric distribution.

The properties shared by all the distributions are checked in test_distribution_properties_general.py, on
parameters for which the pdf is smooth. This file covers the other parameters (in particular a shape alpha < 1),
the parametrization against scipy.stats, the links between distributions and the values at the bounds of the
support.
"""

import warnings

import numpy as np
import pytest
from scipy import stats

from stats_toolbox.parametric.implem import Exponential, Gamma

# Gamma

# Shapes below, at and above 1, crossed with two scales: parameters of shape (4, 2)
GAMMA_ALPHA, GAMMA_THETA = np.meshgrid([0.5, 1.0, 2.5, 10.0], [0.5, 2.0], indexing="ij")


def leading(values) -> np.ndarray:
    """Points on a leading axis, shared by all the elements of a distribution of shape (4, 2)"""
    return np.asarray(values, dtype=np.float64).reshape(-1, 1, 1)


def test_gamma_matches_scipy():
    """pdf, cdf and icdf match scipy.stats.gamma(a=alpha, scale=theta): theta is a scale, not a rate."""
    dist = Gamma(GAMMA_ALPHA, GAMMA_THETA)
    reference = stats.gamma(a=GAMMA_ALPHA, scale=GAMMA_THETA)
    x = leading(np.geomspace(1e-3, 50, 200))
    p = leading(np.linspace(0.001, 0.999, 199))
    np.testing.assert_allclose(dist.pdf(x), reference.pdf(x), rtol=1e-10)
    np.testing.assert_allclose(dist.cdf(x), reference.cdf(x), rtol=1e-10)
    np.testing.assert_allclose(dist.icdf(p), reference.ppf(p), rtol=1e-10)


def test_gamma_of_shape_one_is_exponential():
    """Gamma(1, theta) and Exponential(theta) coincide for every method, mean and var."""
    theta = np.array([0.5, 1.0, 2.0])
    gamma, exponential = Gamma(1, theta), Exponential(theta)
    x = np.linspace(-1, 20, 211)[:, None]
    p = np.linspace(0.001, 0.999, 199)[:, None]
    t = np.linspace(-20, 20, 201)[:, None]
    for method, points in (("pdf", x), ("cdf", x), ("icdf", p), ("cf", t)):
        np.testing.assert_allclose(
            getattr(gamma, method)(points),
            getattr(exponential, method)(points),
            rtol=1e-12,
            atol=1e-15,
            err_msg=method,
        )
    np.testing.assert_allclose(gamma.mean, exponential.mean, rtol=1e-15)
    np.testing.assert_allclose(gamma.var, exponential.var, rtol=1e-15)


def test_gamma_scale_change():
    """theta is a scale: cdf(x) is the cdf of Gamma(alpha, 1) at x / theta, and icdf is multiplied by theta."""
    dist, unit = Gamma(GAMMA_ALPHA, GAMMA_THETA), Gamma(GAMMA_ALPHA, 1)
    x = leading(np.geomspace(1e-3, 50, 200))
    p = leading(np.linspace(0.001, 0.999, 199))
    np.testing.assert_allclose(dist.cdf(x), unit.cdf(x / GAMMA_THETA), rtol=1e-14)
    np.testing.assert_allclose(dist.icdf(p), GAMMA_THETA * unit.icdf(p), rtol=1e-14)


def test_gamma_cf_is_additive_in_shape():
    """The sum of independent Gamma(alpha1, theta) and Gamma(alpha2, theta) is Gamma(alpha1 + alpha2, theta)."""
    alpha1, alpha2, theta = np.array([0.5, 1.0, 3.0]), np.array([0.7, 2.0, 4.5]), 1.5
    t = np.linspace(-50, 50, 1001)[:, None]
    np.testing.assert_allclose(
        Gamma(alpha1, theta).cf(t) * Gamma(alpha2, theta).cf(t),
        Gamma(alpha1 + alpha2, theta).cf(t),
        rtol=1e-12,
    )


def test_gamma_pdf_at_zero():
    """At x = 0, the pdf is +inf for alpha < 1, 1 / theta for alpha = 1 and 0 for alpha > 1, without warning."""
    dist = Gamma([0.5, 1.0, 2.5], 2.0)
    with warnings.catch_warnings(), np.errstate(all="raise"):
        warnings.simplefilter("error")
        pdf = dist.pdf(0.0)
        outside = dist.pdf(-1.0)
    np.testing.assert_array_equal(pdf, [np.inf, 0.5, 0.0])
    np.testing.assert_array_equal(outside, 0.0)


@pytest.mark.parametrize("alpha", [0.5, 1.0, 2.5])
def test_gamma_cdf_at_zero(alpha):
    """The cdf is exactly 0 at x = 0, whatever the shape."""
    assert Gamma(alpha, 2.0).cdf(0.0) == 0.0
