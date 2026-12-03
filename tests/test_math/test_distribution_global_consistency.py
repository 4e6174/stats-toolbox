"""
Global consistency of the distributions: properties shared by all distributions, checking that their methods are
consistent with each other.

Each property is tested on the cases of the catalog in conftest providing what it needs, one class per method.
"""

import numpy as np
import pytest
from conftest import CASES, Case


def cases_with(
    *methods: str,
    moments: bool = False,
    bounded_below: bool = False,
    ndims: tuple[int, ...] | None = None,
    require_mass: bool = True,
    random: bool = False,
) -> list:
    """One pytest.param (case, shape) per shape of each case tested on the global consistency, providing
    `methods`, and the moments or a support bounded below if asked. random=True excludes the point masses, whose
    samples never vary. ndims restricts the shapes to these numbers of
    dimensions. require_mass=False also includes the cases without mass, tested on shapes and broadcasting only"""
    return [
        pytest.param((case, shape), id=f"{case.name}-shape{shape}")
        for case in CASES
        if (not require_mass or case.mass is not None)
        and set(methods).issubset(case.methods)
        and (not moments or case.moments)
        and (not bounded_below or np.isfinite(case.support[0]))
        and (not random or case.random)
        for shape in case.shapes
        if ndims is None or len(shape) in ndims
    ]


def on_cases(*methods: str, **filters):
    """Parametrizes the fixture `built` of conftest on the cases of cases_with(*methods, **filters)"""
    return pytest.mark.parametrize(
        "built", cases_with(*methods, **filters), indirect=True
    )


def column(grid, shape: tuple) -> np.ndarray:
    """Grid of points on a leading axis, broadcast against a distribution of shape `shape`"""
    return np.asarray(grid, dtype=np.float64).reshape(-1, *(1,) * len(shape))


def wide_grid(case: Case) -> np.ndarray:
    """Sorted grid covering the mass and beyond, with points far outside the support"""
    lo, hi = case.mass
    return np.concatenate([[-1e6, -1e3], np.linspace(lo - 5, hi + 5, 2001), [1e3, 1e6]])


def fine_grid(case: Case) -> np.ndarray:
    """Fine grid on the interval holding the mass, for numerical integration"""
    return np.linspace(*case.mass, 20_001)


class TestCdf:
    @on_cases("cdf")
    def test_non_decreasing(self, built):
        """The cdf is non-decreasing on a sorted grid covering the support and beyond."""
        cdf = built.dist.cdf(column(wide_grid(built.case), built.shape))
        assert np.all(np.diff(cdf, axis=0) >= 0)

    @on_cases("cdf")
    def test_in_unit_interval(self, built):
        """The cdf stays in [0, 1], including far outside the support."""
        cdf = built.dist.cdf(column(wide_grid(built.case), built.shape))
        assert np.all((cdf >= 0) & (cdf <= 1))

    @on_cases("cdf")
    def test_limits(self, built):
        """The cdf is close to 0 far on the left and to 1 far on the right."""
        np.testing.assert_allclose(built.dist.cdf(-1e3), 0, rtol=0, atol=1e-12)
        np.testing.assert_allclose(built.dist.cdf(1e3), 1, rtol=0, atol=1e-12)

    @on_cases("cdf", bounded_below=True)
    def test_outside_support(self, built):
        """The cdf is exactly 0 below the support, and exactly 1 above it when it is bounded above."""
        lower, upper = built.case.support
        below = column(lower - np.array([1e6, 1.0, 1e-9]), built.shape)
        np.testing.assert_array_equal(built.dist.cdf(below), 0.0)
        if np.isfinite(upper):
            above = column(upper + np.array([1e-9, 1.0, 1e6]), built.shape)
            np.testing.assert_array_equal(built.dist.cdf(above), 1.0)


class TestPdf:
    @on_cases("pdf")
    def test_non_negative(self, built):
        """The pdf is non-negative on the whole grid."""
        pdf = built.dist.pdf(column(wide_grid(built.case), built.shape))
        assert np.all(pdf >= 0)

    @on_cases("pdf", bounded_below=True)
    def test_zero_outside_support(self, built):
        """The pdf is exactly 0 below the support, and above it when it is bounded above."""
        lower, upper = built.case.support
        below = column(lower - np.array([1e6, 1.0, 1e-9]), built.shape)
        np.testing.assert_array_equal(built.dist.pdf(below), 0.0)
        if np.isfinite(upper):
            above = column(upper + np.array([1e-9, 1.0, 1e6]), built.shape)
            np.testing.assert_array_equal(built.dist.pdf(above), 0.0)

    @on_cases("pdf")
    def test_integrates_to_one(self, built):
        """The trapezoidal integral of the pdf over the support is 1."""
        x = fine_grid(built.case)
        pdf = built.dist.pdf(column(x, built.shape))
        np.testing.assert_allclose(
            np.trapezoid(pdf, x, axis=0),
            1,
            rtol=0,
            atol=built.case.precision.integral_atol,
        )

    @on_cases("pdf", "cdf")
    def test_is_derivative_of_cdf(self, built):
        """The central finite difference of the cdf matches the pdf, away from the bounds of the support."""
        case, dist = built.case, built.dist
        h = 1e-5
        lower, upper = case.support
        x = np.linspace(*case.mass, 2001)
        x = column(x[(x - h > lower) & (x + h < upper)], built.shape)
        derivative = (dist.cdf(x + h) - dist.cdf(x - h)) / (2 * h)
        np.testing.assert_allclose(
            derivative, dist.pdf(x), rtol=0, atol=case.precision.derivative_atol
        )

    @on_cases("pdf", moments=True)
    def test_moments_match_integrated_pdf(self, built):
        """mean and var match the moments obtained by numerical integration of the pdf."""
        case, dist = built.case, built.dist
        x = fine_grid(case)
        xs = column(x, built.shape)
        pdf = dist.pdf(xs)
        mean = np.trapezoid(xs * pdf, x, axis=0)
        var = np.trapezoid((xs - mean) ** 2 * pdf, x, axis=0)
        atol = case.precision.integral_atol
        np.testing.assert_allclose(dist.mean, mean, rtol=0, atol=atol)
        np.testing.assert_allclose(dist.var, var, rtol=0, atol=atol)


class TestIcdf:
    @on_cases("cdf", "icdf")
    def test_is_generalized_inverse(self, built):
        """icdf takes values in the support, and is the generalized inverse of the cdf, which holds even when the
        cdf jumps: cdf(icdf(p)) >= p, and icdf(cdf(x)) <= x for x = icdf(p)."""
        case, dist = built.case, built.dist
        p = column(np.linspace(*case.precision.p_range, 999), built.shape)
        x = dist.icdf(p)
        lower, upper = case.support
        assert np.all((x >= lower) & (x <= upper))
        assert np.all(dist.cdf(x) >= p - case.precision.cdf_of_icdf_atol)
        assert np.all(dist.icdf(dist.cdf(x)) <= x + case.precision.icdf_of_cdf_atol)

    # A density makes the cdf continuous, and its inverse exact
    @on_cases("pdf", "cdf", "icdf")
    def test_inverts_cdf(self, built):
        """cdf(icdf(p)) = p for p in (0, 1), and icdf(cdf(x)) = x for x = icdf(p)."""
        case, dist = built.case, built.dist
        p = column(np.linspace(*case.precision.p_range, 999), built.shape)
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


class TestSampling:
    # Independence of the draws. For independent draws of finite variance, sqrt(n) times the empirical correlation
    # is approximately standard normal: the tests allow 5 standard errors
    N_INDEPENDENCE = 20_000

    # Without the shape (3, 4): sampling 1.2 million points is slow (Beta), and the shapes are tested elsewhere
    @on_cases(moments=True, ndims=(0, 1), random=True)
    def test_moments_match_samples(self, built):
        """mean and var match the empirical moments of a large sample, within 5 standard errors."""
        n = 100_000
        dist = built.dist
        samples = dist.sample(n, rng=0)
        std = np.sqrt(dist.var)
        bias = built.case.precision.sample_moments_atol
        np.testing.assert_array_less(
            np.abs(samples.mean(axis=0) - dist.mean), 5 * std / np.sqrt(n) + bias
        )
        # Standard error of the empirical variance, with a kurtosis of at most 9 (Exponential).
        # Gamma has a kurtosis 3 + 6 / alpha <= 6 for alpha >= 2, and Beta a lower one for alpha, beta >= 2
        np.testing.assert_array_less(
            np.abs(samples.var(axis=0) - dist.var),
            5 * dist.var * np.sqrt(8 / n) + bias,
        )

    # Cases without mass included: the cases enlarged by their bounds or weights are the most exposed to correlated
    # copies. Shape () excluded: a single element has no pair
    @on_cases(ndims=(1, 2), require_mass=False, random=True)
    def test_elements_are_independent(self, built):
        """sample(n) draws the elements of the distribution independently of each other: every pair of elements is
        uncorrelated."""
        n = self.N_INDEPENDENCE
        samples = built.dist.sample(n, rng=0).reshape(n, -1)
        corr = np.corrcoef(samples, rowvar=False)
        off_diagonal = corr[~np.eye(len(corr), dtype=bool)]
        np.testing.assert_array_less(np.abs(off_diagonal), 5 / np.sqrt(n))

    # Shape () excluded: no axis to broadcast over
    @on_cases("icdf", ndims=(1, 2))
    def test_icdf_broadcast_draws_are_comonotonic(self, built):
        """Uniforms of shape (n, 1, ..., 1) broadcast by the icdf over the elements give perfectly rank-correlated
        draws: sorted by the uniform, the draws of every element are non-decreasing."""
        n, shape = self.N_INDEPENDENCE, built.shape
        u = np.random.default_rng(1).uniform(size=(n, *(1,) * len(shape)))
        samples = built.dist.icdf(u)
        assert samples.shape == (n, *shape)
        sorted_samples = samples[np.argsort(u.ravel())]
        assert (np.diff(sorted_samples, axis=0) >= 0).all()


class TestCf:
    @on_cases("cf")
    def test_at_zero_is_one(self, built):
        """cf(0) is 1, exactly unless the case relaxes it, and cf is continuous at 0 (limit case of Uniform)."""
        dist = built.dist
        np.testing.assert_allclose(
            dist.cf(0.0), 1, rtol=0, atol=built.case.precision.cf_at_zero_atol
        )
        np.testing.assert_allclose(
            dist.cf(column([-1e-8, 1e-8], built.shape)), 1, rtol=0, atol=1e-7
        )

    @on_cases("cf")
    def test_modulus_at_most_one(self, built):
        """|cf(t)| <= 1 on a grid of t."""
        cf = built.dist.cf(column(np.linspace(-50, 50, 2001), built.shape))
        assert np.all(np.abs(cf) <= 1 + 1e-12 + built.case.precision.cf_modulus_atol)

    @on_cases("pdf", "cf")
    def test_matches_integrated_pdf(self, built):
        """cf(t) matches the numerical integral of exp(itx) pdf(x) over the support."""
        case, dist = built.case, built.dist
        x = fine_grid(case)
        xs = column(x, built.shape)
        pdf = dist.pdf(xs)
        for t in (-5.0, -1.0, 0.3, 1.0, 5.0):
            integral = np.trapezoid(np.exp(1j * t * xs) * pdf, x, axis=0)
            np.testing.assert_allclose(
                dist.cf(t), integral, rtol=0, atol=case.precision.integral_atol
            )
