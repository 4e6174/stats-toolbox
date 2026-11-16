"""
Mathematical properties shared by all distributions.

Each case declares the methods it provides, and each property is tested on the cases providing what it needs.
"""

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pytest
from conftest import SHAPES

from stats_toolbox.condition.core import (
    Bounds,
    CensoredDistribution,
    TruncatedDistribution,
)
from stats_toolbox.core import Distribution
from stats_toolbox.non_parametric.core import KDEDistribution, LinearApproxDistribution
from stats_toolbox.parametric.implem import Beta, Exponential, Gamma, Normal, Uniform


@dataclass
class Precision:
    """Tolerances of the properties, to relax for approximated distributions"""

    # Numerical integrals of the pdf: total mass, moments, cf
    integral_atol: float = 1e-3
    # Finite difference of the cdf against the pdf
    derivative_atol: float = 1e-6
    # cdf(icdf(p)) against p
    cdf_of_icdf_atol: float = 1e-12
    # icdf(cdf(x)) against x
    icdf_of_cdf_atol: float = 1e-10
    # Probabilities at which the icdf is tested, narrower when the tails are coarsely approximated
    p_range: tuple[float, float] = (0.001, 0.999)


@dataclass
class PropertyCase:
    name: str
    make: Callable[[tuple], Distribution]  # distribution of the given shape
    support: tuple[float, float]  # [lower, upper], infinite bounds when unbounded
    mass: tuple[
        float, float
    ]  # interval holding all the mass, up to ~1e-12, for the parameters used
    methods: set[str]  # provided among "pdf", "cdf", "icdf", "cf" and "moments"
    shapes: list[tuple] = field(default_factory=lambda: SHAPES)
    precision: Precision = field(default_factory=Precision)


def make_exponential(shape: tuple) -> Exponential:
    rng = np.random.default_rng(0)
    return Exponential(rng.uniform(0.5, 2, size=shape))


def make_normal(shape: tuple) -> Normal:
    rng = np.random.default_rng(0)
    return Normal(rng.normal(size=shape), rng.uniform(0.5, 1.5, size=shape))


def make_uniform(shape: tuple) -> Uniform:
    return Uniform()


def make_gamma(shape: tuple) -> Gamma:
    rng = np.random.default_rng(0)
    return Gamma(rng.uniform(2, 5, size=shape), rng.uniform(0.5, 2, size=shape))


def make_beta(shape: tuple) -> Beta:
    rng = np.random.default_rng(0)
    return Beta(rng.uniform(2, 5, size=shape), rng.uniform(2, 5, size=shape))


def make_kde(shape: tuple) -> KDEDistribution:
    rng = np.random.default_rng(0)
    return KDEDistribution(
        rng.normal(size=(50, *shape)), rng.uniform(0.3, 0.8, size=shape)
    )


def make_linear_shared_grid(shape: tuple) -> LinearApproxDistribution:
    """Discretization of make_normal, on grids shared by all the elements"""
    normal = make_normal(shape)
    points = (-1, *(1,) * len(shape))  # grid on a leading axis
    x = np.linspace(-15, 15, 401)
    p = np.linspace(0.001, 0.999, 201)
    t = np.arange(-200, 201) * 0.05  # holds t = 0 exactly
    dist = LinearApproxDistribution(shape)
    dist.set_method("pdf", x, normal.pdf(x.reshape(points)))
    dist.set_method("cdf", x, normal.cdf(x.reshape(points)))
    dist.set_method("icdf", p, normal.icdf(p.reshape(points)))
    dist.set_method("cf", t, normal.cf(t.reshape(points)))
    dist.set_property("mean", normal.mean)
    dist.set_property("var", normal.var)
    return dist


def make_linear_per_element_grid(shape: tuple) -> LinearApproxDistribution:
    """Discretization of make_normal, on grids of shape (n_grid, *shape) adapted to each element"""
    normal = make_normal(shape)
    points = (-1, *(1,) * len(shape))  # grid on a leading axis
    x = normal.mean + np.sqrt(normal.var) * np.linspace(-8, 8, 201).reshape(points)
    p = np.broadcast_to(np.linspace(0.001, 0.999, 201).reshape(points), (201, *shape))
    t = np.broadcast_to((np.arange(-200, 201) * 0.05).reshape(points), (401, *shape))
    dist = LinearApproxDistribution(shape)
    dist.set_method("pdf", x, normal.pdf(x))
    dist.set_method("cdf", x, normal.cdf(x))
    dist.set_method("icdf", p, normal.icdf(p))
    dist.set_method("cf", t, normal.cf(t))
    dist.set_property("mean", normal.mean)
    dist.set_property("var", normal.var)
    return dist


def make_truncated_normal(shape: tuple) -> TruncatedDistribution:
    return TruncatedDistribution(make_normal(shape), Bounds(-1.0, 2.0))


def make_censored_normal(shape: tuple) -> CensoredDistribution:
    return CensoredDistribution(make_normal(shape), Bounds(-1.0, 1.0))


PROPERTY_CASES = [
    # mean in [0.5, 2]
    PropertyCase(
        name="exponential",
        make=make_exponential,
        support=(0.0, np.inf),
        mass=(0.0, 60.0),
        methods={"pdf", "cdf", "icdf", "cf", "moments"},
    ),
    # mean ~ N(0, 1), std in [0.5, 1.5]
    PropertyCase(
        name="normal",
        make=make_normal,
        support=(-np.inf, np.inf),
        mass=(-15.0, 15.0),
        methods={"pdf", "cdf", "icdf", "cf", "moments"},
    ),
    PropertyCase(
        name="uniform",
        make=make_uniform,
        support=(0.0, 1.0),
        mass=(0.0, 1.0),
        methods={"pdf", "cdf", "icdf", "cf", "moments"},
        shapes=[()],
    ),
    # alpha in [2, 5], theta in [0.5, 2]. The mass beyond 100 is ~5e-17 in the worst case alpha = 5, theta = 2
    PropertyCase(
        name="gamma",
        make=make_gamma,
        support=(0.0, np.inf),
        mass=(0.0, 100.0),
        methods={"pdf", "cdf", "icdf", "cf", "moments"},
    ),
    # alpha, beta in [2, 5]. No characteristic function
    PropertyCase(
        name="beta",
        make=make_beta,
        support=(0.0, 1.0),
        mass=(0.0, 1.0),
        methods={"pdf", "cdf", "icdf", "moments"},
    ),
    # 50 samples ~ N(0, 1), kernel std in [0.3, 0.8]. No icdf
    PropertyCase(
        name="kde",
        make=make_kde,
        support=(-np.inf, np.inf),
        mass=(-15.0, 15.0),
        methods={"pdf", "cdf", "cf", "moments"},
    ),
    # Approximations of the parameters of `normal`. The derivative of the piecewise linear cdf is a staircase.
    # The icdf grid is coarse in the tails: icdf is tested on [0.01, 0.99], with errors ~6e-4 on p, amplified
    # up to ~1.3e-2 on x by the slope of icdf
    PropertyCase(
        name="linear_shared_grid",
        make=make_linear_shared_grid,
        support=(-np.inf, np.inf),
        mass=(-15.0, 15.0),
        methods={"pdf", "cdf", "icdf", "cf", "moments"},
        precision=Precision(
            derivative_atol=3e-2,
            cdf_of_icdf_atol=1e-3,
            icdf_of_cdf_atol=2e-2,
            p_range=(0.01, 0.99),
        ),
    ),
    # Same, and the grid step up to 0.12 for std 1.5 biases the variance of the interpolated pdf by ~2e-3
    PropertyCase(
        name="linear_per_element_grid",
        make=make_linear_per_element_grid,
        support=(-np.inf, np.inf),
        mass=(-15.0, 15.0),
        methods={"pdf", "cdf", "icdf", "cf", "moments"},
        precision=Precision(
            integral_atol=5e-3,
            derivative_atol=3e-2,
            cdf_of_icdf_atol=1e-3,
            icdf_of_cdf_atol=2e-2,
            p_range=(0.01, 0.99),
        ),
    ),
    # Parameters of `normal`, truncated to [-1, 2]
    PropertyCase(
        name="truncated_normal",
        make=make_truncated_normal,
        support=(-1.0, 2.0),
        mass=(-1.0, 2.0),
        methods={"pdf", "cdf", "icdf"},
    ),
    # Parameters of `normal`, censored to [-1, 1]: atoms at the bounds, no pdf
    PropertyCase(
        name="censored_normal",
        make=make_censored_normal,
        support=(-1.0, 1.0),
        mass=(-1.0, 1.0),
        methods={"cdf", "icdf"},
    ),
]


def cases_with(*methods: str, bounded_below: bool = False) -> list:
    """One pytest.param per shape of each case providing `methods`, and bounded below if asked"""
    return [
        pytest.param(case, shape, id=f"{case.name}-shape{shape}")
        for case in PROPERTY_CASES
        if case.methods.issuperset(methods)
        and (not bounded_below or np.isfinite(case.support[0]))
        for shape in case.shapes
    ]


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
    return np.linspace(*case.mass, 20_001)


# cdf


@pytest.mark.parametrize(("case", "shape"), cases_with("cdf"))
def test_cdf_non_decreasing(case, shape):
    """The cdf is non-decreasing on a sorted grid covering the support and beyond."""
    cdf = build(case, shape).cdf(column(wide_grid(case), shape))
    assert np.all(np.diff(cdf, axis=0) >= 0)


@pytest.mark.parametrize(("case", "shape"), cases_with("cdf"))
def test_cdf_in_unit_interval(case, shape):
    """The cdf stays in [0, 1], including far outside the support."""
    cdf = build(case, shape).cdf(column(wide_grid(case), shape))
    assert np.all((cdf >= 0) & (cdf <= 1))


@pytest.mark.parametrize(("case", "shape"), cases_with("cdf"))
def test_cdf_limits(case, shape):
    """The cdf is close to 0 far on the left and to 1 far on the right."""
    dist = build(case, shape)
    np.testing.assert_allclose(dist.cdf(-1e3), 0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(dist.cdf(1e3), 1, rtol=0, atol=1e-12)


@pytest.mark.parametrize(("case", "shape"), cases_with("cdf", bounded_below=True))
def test_cdf_outside_support(case, shape):
    """The cdf is exactly 0 below the support, and exactly 1 above it when it is bounded above."""
    dist = build(case, shape)
    lower, upper = case.support
    below = column(lower - np.array([1e6, 1.0, 1e-9]), shape)
    np.testing.assert_array_equal(dist.cdf(below), 0.0)
    if np.isfinite(upper):
        above = column(upper + np.array([1e-9, 1.0, 1e6]), shape)
        np.testing.assert_array_equal(dist.cdf(above), 1.0)


# pdf


@pytest.mark.parametrize(("case", "shape"), cases_with("pdf"))
def test_pdf_non_negative(case, shape):
    """The pdf is non-negative on the whole grid."""
    pdf = build(case, shape).pdf(column(wide_grid(case), shape))
    assert np.all(pdf >= 0)


@pytest.mark.parametrize(("case", "shape"), cases_with("pdf", bounded_below=True))
def test_pdf_zero_outside_support(case, shape):
    """The pdf is exactly 0 below the support, and above it when it is bounded above."""
    dist = build(case, shape)
    lower, upper = case.support
    below = column(lower - np.array([1e6, 1.0, 1e-9]), shape)
    np.testing.assert_array_equal(dist.pdf(below), 0.0)
    if np.isfinite(upper):
        above = column(upper + np.array([1e-9, 1.0, 1e6]), shape)
        np.testing.assert_array_equal(dist.pdf(above), 0.0)


@pytest.mark.parametrize(("case", "shape"), cases_with("pdf"))
def test_pdf_integrates_to_one(case, shape):
    """The trapezoidal integral of the pdf over the support is 1."""
    x = fine_grid(case)
    pdf = build(case, shape).pdf(column(x, shape))
    np.testing.assert_allclose(
        np.trapezoid(pdf, x, axis=0), 1, rtol=0, atol=case.precision.integral_atol
    )


@pytest.mark.parametrize(("case", "shape"), cases_with("pdf", "cdf"))
def test_pdf_is_derivative_of_cdf(case, shape):
    """The central finite difference of the cdf matches the pdf, away from the bounds of the support."""
    h = 1e-5
    lower, upper = case.support
    x = np.linspace(*case.mass, 2001)
    x = column(x[(x - h > lower) & (x + h < upper)], shape)
    dist = build(case, shape)
    derivative = (dist.cdf(x + h) - dist.cdf(x - h)) / (2 * h)
    np.testing.assert_allclose(
        derivative, dist.pdf(x), rtol=0, atol=case.precision.derivative_atol
    )


# icdf


@pytest.mark.parametrize(("case", "shape"), cases_with("cdf", "icdf"))
def test_icdf_is_generalized_inverse(case, shape):
    """icdf takes values in the support, and is the generalized inverse of the cdf, which holds even when the
    cdf jumps: cdf(icdf(p)) >= p, and icdf(cdf(x)) <= x for x = icdf(p)."""
    dist = build(case, shape)
    p = column(np.linspace(*case.precision.p_range, 999), shape)
    x = dist.icdf(p)
    lower, upper = case.support
    assert np.all((x >= lower) & (x <= upper))
    assert np.all(dist.cdf(x) >= p - case.precision.cdf_of_icdf_atol)
    assert np.all(dist.icdf(dist.cdf(x)) <= x + case.precision.icdf_of_cdf_atol)


# A density makes the cdf continuous, and its inverse exact
@pytest.mark.parametrize(("case", "shape"), cases_with("pdf", "cdf", "icdf"))
def test_icdf_inverts_cdf(case, shape):
    """cdf(icdf(p)) = p for p in (0, 1), and icdf(cdf(x)) = x for x = icdf(p)."""
    dist = build(case, shape)
    p = column(np.linspace(*case.precision.p_range, 999), shape)
    x = dist.icdf(p)
    np.testing.assert_allclose(
        dist.cdf(x),
        np.broadcast_to(p, x.shape),
        rtol=0,
        atol=case.precision.cdf_of_icdf_atol,
    )
    np.testing.assert_allclose(
        dist.icdf(dist.cdf(x)), x, rtol=0, atol=case.precision.icdf_of_cdf_atol
    )


# Moments


@pytest.mark.parametrize(("case", "shape"), cases_with("pdf", "moments"))
def test_moments_match_integrated_pdf(case, shape):
    """mean and var match the moments obtained by numerical integration of the pdf."""
    dist = build(case, shape)
    x = fine_grid(case)
    xs = column(x, shape)
    pdf = dist.pdf(xs)
    mean = np.trapezoid(xs * pdf, x, axis=0)
    var = np.trapezoid((xs - mean) ** 2 * pdf, x, axis=0)
    np.testing.assert_allclose(
        dist.mean, mean, rtol=0, atol=case.precision.integral_atol
    )
    np.testing.assert_allclose(dist.var, var, rtol=0, atol=case.precision.integral_atol)


@pytest.mark.parametrize(("case", "shape"), cases_with("moments"))
def test_moments_match_samples(case, shape):
    """mean and var match the empirical moments of a large sample, within 5 standard errors."""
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


@pytest.mark.parametrize(("case", "shape"), cases_with("cf"))
def test_cf_at_zero_is_one(case, shape):
    """cf(0) is exactly 1, and cf is continuous at 0 (limit case of Uniform)."""
    dist = build(case, shape)
    np.testing.assert_array_equal(dist.cf(0.0), 1)
    np.testing.assert_allclose(
        dist.cf(column([-1e-8, 1e-8], shape)), 1, rtol=0, atol=1e-7
    )


@pytest.mark.parametrize(("case", "shape"), cases_with("cf"))
def test_cf_modulus_at_most_one(case, shape):
    """|cf(t)| <= 1 on a grid of t."""
    cf = build(case, shape).cf(column(np.linspace(-50, 50, 2001), shape))
    assert np.all(np.abs(cf) <= 1 + 1e-12)


@pytest.mark.parametrize(("case", "shape"), cases_with("pdf", "cf"))
def test_cf_matches_integrated_pdf(case, shape):
    """cf(t) matches the numerical integral of exp(itx) pdf(x) over the support."""
    dist = build(case, shape)
    x = fine_grid(case)
    xs = column(x, shape)
    pdf = dist.pdf(xs)
    for t in (-5.0, -1.0, 0.3, 1.0, 5.0):
        integral = np.trapezoid(np.exp(1j * t * xs) * pdf, x, axis=0)
        np.testing.assert_allclose(
            dist.cf(t), integral, rtol=0, atol=case.precision.integral_atol
        )
