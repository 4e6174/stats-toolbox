"""
Accuracy of relax on distributions with an atom at a bound of the grid.
"""

import numpy as np
import pytest

from stats_toolbox.distribution import Gamma, relax
from stats_toolbox.transforms import (
    Bounds,
    CensoredDistribution,
    MixtureDistribution,
)

BASE = Gamma(alpha=2.0, theta=15.0)


@pytest.mark.parametrize(
    "bounds, atom",
    [
        (Bounds(upper=60.0), 1 - BASE.cdf(60.0)),
        (Bounds(lower=20.0), BASE.cdf(20.0)),
    ],
    ids=["atom_at_upper_bound", "atom_at_lower_bound"],
)
def test_cf_of_a_censored_distribution_is_one_at_zero(bounds, atom):
    """The mass of an atom on an end point of the grid weighs the same in the cf as in the cdf: cf(0) is 1, not
    1 + atom / 2, whatever the number of points."""
    assert atom > 0.05
    for n_points in (2**10, 2**12):
        relaxed = relax(CensoredDistribution(BASE, bounds), n_points=n_points)
        np.testing.assert_allclose(abs(relaxed.cf(0.0)), 1.0, atol=1e-6)


def test_cf_of_a_censored_distribution_matches_its_exact_value():
    """The cf of min(X, c) is the integral of exp(i t x) f(x) on [0, c] plus the atom at c, up to the interpolation
    of the cf, small for the lowest frequencies."""
    c = 60.0
    relaxed = relax(CensoredDistribution(BASE, Bounds(upper=c)), cf_padding=64)
    x = np.linspace(0.0, c, 400_001)
    for t in (0.05, 0.2, 0.5):
        integrand = BASE.pdf(x) * np.exp(1j * t * x)
        integral = np.trapezoid(integrand, x)
        exact = integral + (1 - BASE.cdf(c)) * np.exp(1j * t * c)
        np.testing.assert_allclose(relaxed.cf(t), exact, atol=2e-3)


def test_extent_of_a_heavy_tailed_mixture_comes_from_its_cdf():
    """A mixture has a cdf, a mean and a variance but no icdf. Its extent is searched from the cdf, not placed
    as a normal law of the same moments would be, which stops short of the heavy tail: relax works, and the cdf
    of the relaxed mixture reaches 1."""
    mixture = MixtureDistribution(
        [Gamma(alpha=2.0, theta=5.0), Gamma(alpha=3.0, theta=60.0)], [0.9, 0.1]
    )
    relaxed = relax(mixture)
    for level in (0.5, 0.9, 0.99):
        np.testing.assert_allclose(mixture.cdf(relaxed.icdf(level)), level, atol=1e-3)
    assert relaxed.cdf(1500.0) > 1 - 1e-5
