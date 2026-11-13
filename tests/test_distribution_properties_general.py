"""Mathematical properties shared by all the parametric distributions.

Each property is checked on Exponential, Normal, Gamma and Beta for every shape of SHAPES, and on Uniform, whose shape
is always (). The points are given on a leading axis of shape (n, 1, ..., 1), shared by all the elements of the
distribution. The properties and reference values proper to one distribution are checked in
test_distribution_properties_specific.py, the accuracy of LinearApprox in test_distribution_values.py.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pytest
from conftest import CASES, SHAPES

from stats_toolbox.core import Distribution
from stats_toolbox.parametric.implem import Uniform

PARAMETRIC_CASES = {case.name: case for case in CASES}


@dataclass
class PropertyCase:
    name: str
    make: Callable[[tuple], Distribution]
    support: tuple[float, float]  # [lower, upper], infinite bounds when unbounded
    mass: tuple[
        float, float
    ]  # interval holding all the mass, up to ~1e-12, for the parameters used


def from_conftest(name: str) -> Callable[[tuple], Distribution]:
    """Factory of the conftest case `name`, with parameters of the given shape"""
    case = PARAMETRIC_CASES[name]
    return lambda shape: case.factory(case.make_params(np.random.default_rng(0), shape))


# Exponential: mean in [0.5, 2]. Normal: mean ~ N(0, 1), std in [0.5, 1.5]
EXPONENTIAL = PropertyCase(
    "exponential", from_conftest("exponential"), (0.0, np.inf), (0.0, 60.0)
)
NORMAL = PropertyCase(
    "normal", from_conftest("normal"), (-np.inf, np.inf), (-15.0, 15.0)
)
UNIFORM = PropertyCase("uniform", lambda shape: Uniform(), (0.0, 1.0), (0.0, 1.0))
# Gamma: alpha in [2, 5], theta in [0.5, 2]. The mass beyond 100 is ~5e-17 in the worst case alpha = 5, theta = 2
GAMMA = PropertyCase("gamma", from_conftest("gamma"), (0.0, np.inf), (0.0, 100.0))
# Beta: alpha, beta in [2, 5]
BETA = PropertyCase("beta", from_conftest("beta"), (0.0, 1.0), (0.0, 1.0))


def with_shapes(cases: list[PropertyCase]) -> list:
    """One pytest.param per distribution and shape: every shape of SHAPES, only () for Uniform"""
    return [
        pytest.param(case, shape, id=f"{case.name}-shape{shape}")
        for case in cases
        for shape in ([()] if case is UNIFORM else SHAPES)
    ]


ALL = with_shapes([EXPONENTIAL, NORMAL, UNIFORM, GAMMA, BETA])
BOUNDED = with_shapes([EXPONENTIAL, UNIFORM, GAMMA, BETA])
# Beta has no characteristic function
WITH_CF = with_shapes([EXPONENTIAL, NORMAL, UNIFORM, GAMMA])


def build(case: PropertyCase, shape: tuple) -> Distribution:
    dist = case.make(shape)
    assert dist.shape == shape
    return dist


def column(grid, shape: tuple) -> np.ndarray:
    """Grid of points on a leading axis, broadcast against a distribution of shape `shape`"""
    return np.asarray(grid, dtype=np.float64).reshape(-1, *(1,) * len(shape))


def wide_grid(case: PropertyCase) -> np.ndarray:
    """Sorted grid covering the mass and beyond, with points far outside the support"""
    lo, hi = case.mass
    return np.concatenate([[-1e6, -1e3], np.linspace(lo - 5, hi + 5, 2001), [1e3, 1e6]])


def fine_grid(case: PropertyCase) -> np.ndarray:
    """Fine grid on the interval holding the mass, for numerical integration"""
    return np.linspace(*case.mass, 200_001)


# cdf


@pytest.mark.parametrize(("case", "shape"), ALL)
def test_cdf_non_decreasing(case, shape):
    """P1: the cdf is non-decreasing on a sorted grid covering the support and beyond."""
    cdf = build(case, shape).cdf(column(wide_grid(case), shape))
    assert np.all(np.diff(cdf, axis=0) >= 0)


@pytest.mark.parametrize(("case", "shape"), ALL)
def test_cdf_in_unit_interval(case, shape):
    """P2: the cdf stays in [0, 1], including far outside the support."""
    cdf = build(case, shape).cdf(column(wide_grid(case), shape))
    assert np.all((cdf >= 0) & (cdf <= 1))


@pytest.mark.parametrize(("case", "shape"), ALL)
def test_cdf_limits(case, shape):
    """P3: the cdf is close to 0 far on the left and to 1 far on the right."""
    dist = build(case, shape)
    np.testing.assert_allclose(dist.cdf(-1e3), 0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(dist.cdf(1e3), 1, rtol=0, atol=1e-12)


@pytest.mark.parametrize(("case", "shape"), BOUNDED)
def test_cdf_outside_support(case, shape):
    """P6: the cdf is exactly 0 below the support, and exactly 1 above it when it is bounded above."""
    dist = build(case, shape)
    lower, upper = case.support
    below = column(lower - np.array([1e6, 1.0, 1e-9]), shape)
    np.testing.assert_array_equal(dist.cdf(below), 0.0)
    if np.isfinite(upper):
        above = column(upper + np.array([1e-9, 1.0, 1e6]), shape)
        np.testing.assert_array_equal(dist.cdf(above), 1.0)


# pdf


@pytest.mark.parametrize(("case", "shape"), ALL)
def test_pdf_non_negative(case, shape):
    """P4: the pdf is non-negative on the whole grid."""
    pdf = build(case, shape).pdf(column(wide_grid(case), shape))
    assert np.all(pdf >= 0)


@pytest.mark.parametrize(("case", "shape"), BOUNDED)
def test_pdf_zero_outside_support(case, shape):
    """P5: the pdf is exactly 0 below the support, and above it when it is bounded above."""
    dist = build(case, shape)
    lower, upper = case.support
    below = column(lower - np.array([1e6, 1.0, 1e-9]), shape)
    np.testing.assert_array_equal(dist.pdf(below), 0.0)
    if np.isfinite(upper):
        above = column(upper + np.array([1e-9, 1.0, 1e6]), shape)
        np.testing.assert_array_equal(dist.pdf(above), 0.0)


@pytest.mark.parametrize(("case", "shape"), ALL)
def test_pdf_integrates_to_one(case, shape):
    """P7: the trapezoidal integral of the pdf over the support is 1."""
    x = fine_grid(case)
    pdf = build(case, shape).pdf(column(x, shape))
    np.testing.assert_allclose(np.trapezoid(pdf, x, axis=0), 1, rtol=0, atol=1e-3)


@pytest.mark.parametrize(("case", "shape"), ALL)
def test_pdf_is_derivative_of_cdf(case, shape):
    """P8: the central finite difference of the cdf matches the pdf, away from the bounds of the support."""
    h = 1e-5
    lower, upper = case.support
    x = np.linspace(*case.mass, 2001)
    x = column(x[(x - h > lower) & (x + h < upper)], shape)
    dist = build(case, shape)
    derivative = (dist.cdf(x + h) - dist.cdf(x - h)) / (2 * h)
    np.testing.assert_allclose(derivative, dist.pdf(x), rtol=0, atol=1e-6)


# icdf


@pytest.mark.parametrize(("case", "shape"), ALL)
def test_icdf_inverts_cdf(case, shape):
    """P9: cdf(icdf(p)) = p for p in (0, 1), and icdf(cdf(x)) = x for x = icdf(p) in the support."""
    dist = build(case, shape)
    p = column(np.linspace(0.001, 0.999, 999), shape)
    x = dist.icdf(p)
    lower, upper = case.support
    assert np.all((x >= lower) & (x <= upper))
    np.testing.assert_allclose(
        dist.cdf(x), np.broadcast_to(p, x.shape), rtol=1e-10, atol=1e-12
    )
    np.testing.assert_allclose(dist.icdf(dist.cdf(x)), x, rtol=1e-8, atol=1e-10)


# Moments


@pytest.mark.parametrize(("case", "shape"), ALL)
def test_moments_match_integrated_pdf(case, shape):
    """P10: mean and var match the moments obtained by numerical integration of the pdf."""
    dist = build(case, shape)
    x = fine_grid(case)
    xs = column(x, shape)
    pdf = dist.pdf(xs)
    mean = np.trapezoid(xs * pdf, x, axis=0)
    var = np.trapezoid((xs - mean) ** 2 * pdf, x, axis=0)
    np.testing.assert_allclose(dist.mean, mean, rtol=0, atol=1e-3)
    np.testing.assert_allclose(dist.var, var, rtol=0, atol=1e-3)


@pytest.mark.parametrize(("case", "shape"), ALL)
def test_moments_match_samples(case, shape):
    """P10: mean and var match the empirical moments of a large sample, within 5 standard errors."""
    n = 100_000
    dist = build(case, shape)
    # sample draws from the global numpy generator
    np.random.seed(0)
    samples = dist.sample(n)
    std = np.sqrt(dist.var)
    np.testing.assert_array_less(
        np.abs(samples.mean(axis=0) - dist.mean), 5 * std / np.sqrt(n)
    )
    # Standard error of the empirical variance, with a kurtosis of at most 9 (Exponential).
    # Gamma has a kurtosis 3 + 6 / alpha <= 6 for alpha >= 2, and Beta a lower one for alpha, beta >= 2
    np.testing.assert_array_less(
        np.abs(samples.var(axis=0) - dist.var), 5 * dist.var * np.sqrt(8 / n)
    )


# Characteristic function


@pytest.mark.parametrize(("case", "shape"), WITH_CF)
def test_cf_at_zero_is_one(case, shape):
    """P11: cf(0) is exactly 1, and cf is continuous at 0 (limit case of Uniform)."""
    dist = build(case, shape)
    np.testing.assert_array_equal(dist.cf(0.0), 1)
    np.testing.assert_allclose(
        dist.cf(column([-1e-8, 1e-8], shape)), 1, rtol=0, atol=1e-7
    )


@pytest.mark.parametrize(("case", "shape"), WITH_CF)
def test_cf_modulus_at_most_one(case, shape):
    """P12: |cf(t)| <= 1 on a grid of t."""
    cf = build(case, shape).cf(column(np.linspace(-50, 50, 2001), shape))
    assert np.all(np.abs(cf) <= 1 + 1e-12)


@pytest.mark.parametrize(("case", "shape"), WITH_CF)
def test_cf_matches_integrated_pdf(case, shape):
    """P13: cf(t) matches the numerical integral of exp(itx) pdf(x) over the support."""
    dist = build(case, shape)
    x = fine_grid(case)
    xs = column(x, shape)
    pdf = dist.pdf(xs)
    for t in (-5.0, -1.0, 0.3, 1.0, 5.0):
        integral = np.trapezoid(np.exp(1j * t * xs) * pdf, x, axis=0)
        np.testing.assert_allclose(dist.cf(t), integral, rtol=0, atol=1e-3)
