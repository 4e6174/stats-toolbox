"""
Specific properties of each distribution: the identity that defines it, or a known limit case.

Tested on small explicit parameters, without the catalog of conftest.
"""

import numpy as np
import pytest

from stats_toolbox.convolution import FourierGrid, convolve
from stats_toolbox.distribution import (
    Beta,
    Dirac,
    Exponential,
    Gamma,
    KDEDistribution,
    LogLogistic,
    LogNormal,
    Normal,
    Uniform,
)
from stats_toolbox.transforms import (
    AffineTransformationDistribution,
    Bounds,
    CensoredDistribution,
    MixtureDistribution,
    TruncatedDistribution,
)


def leading(values) -> np.ndarray:
    """Points on a leading axis, shared by all the elements of a distribution of two dimensions"""
    return np.asarray(values, dtype=np.float64).reshape(-1, 1, 1)


# Dirac


def test_dirac_samples_are_zero():
    """Every sample of a point mass at 0 is 0."""
    np.testing.assert_array_equal(Dirac().sample(100, rng=0), 0)


def test_convolution_with_dirac_shifts_the_other_law():
    """Normal(m, s) + atom at b is Normal(m + b, s), at the grid points."""
    m, s, b = np.array([-1.0, 0.0, 2.0]), np.array([0.5, 1.0, 1.5]), 0.7
    grid = FourierGrid(x0=-15.0, dx=0.02, n=2**11)
    shifted = AffineTransformationDistribution(Dirac(), loc=b, scale=1.0)
    total = convolve([Normal(m, s), shifted], grid, via="cf")
    x = grid.x[:, None]
    np.testing.assert_allclose(
        total.pdf(x), Normal(m + b, s).pdf(x), rtol=1e-6, atol=1e-8
    )


# Exponential


def test_exponential_is_memoryless():
    """P(X > s + t) = P(X > s) P(X > t)."""
    dist = Exponential(np.array([0.5, 1.0, 2.0]))
    s, t = np.linspace(0, 5, 51)[:, None, None], np.linspace(0, 5, 51)[:, None]
    np.testing.assert_allclose(
        1 - dist.cdf(s + t),
        (1 - dist.cdf(s)) * (1 - dist.cdf(t)),
        rtol=1e-12,
        atol=1e-15,
    )


# Normal


def test_normal_cf_is_stable_under_sum():
    """The sum of independent N(mu1, s1) and N(mu2, s2) is N(mu1 + mu2, sqrt(s1^2 + s2^2))."""
    mu1, s1, mu2, s2 = np.array([-1.0, 0.0, 2.0]), np.array([0.5, 1.0, 3.0]), 0.7, 1.2
    t = np.linspace(-5, 5, 101)[:, None]
    np.testing.assert_allclose(
        Normal(mu1, s1).cf(t) * Normal(mu2, s2).cf(t),
        Normal(mu1 + mu2, np.sqrt(s1**2 + s2**2)).cf(t),
        rtol=1e-12,
        atol=1e-15,
    )


# Gamma

# Shapes below, at and above 1, crossed with two scales: parameters of shape (4, 2)
GAMMA_ALPHA, GAMMA_THETA = np.meshgrid([0.5, 1.0, 2.5, 10.0], [0.5, 2.0], indexing="ij")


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


# Beta

# Shapes below, at and above 1, crossed in every combination: parameters of shape (4, 4)
BETA_ALPHA, BETA_BETA = np.meshgrid(
    [0.5, 1.0, 2.5, 10.0], [0.5, 1.0, 2.5, 10.0], indexing="ij"
)


def test_beta_of_shapes_one_is_uniform():
    """Beta(1, 1) and Uniform() coincide for pdf, cdf, icdf, mean and var, bounds of the support included."""
    beta, uniform = Beta(1, 1), Uniform()
    x = np.concatenate([[-1.0, 0.0], np.linspace(0.001, 0.999, 999), [1.0, 2.0]])
    p = np.linspace(0.0, 1.0, 1001)
    for method, points in (("pdf", x), ("cdf", x), ("icdf", p)):
        np.testing.assert_allclose(
            getattr(beta, method)(points),
            getattr(uniform, method)(points),
            rtol=1e-14,
            err_msg=method,
        )
    np.testing.assert_allclose(beta.mean, uniform.mean, rtol=1e-15)
    np.testing.assert_allclose(beta.var, uniform.var, rtol=1e-15)


def test_beta_symmetry():
    """1 - X follows Beta(beta, alpha): cdf(x) = 1 - cdf'(1 - x) and pdf(x) = pdf'(1 - x)."""
    dist, mirror = Beta(BETA_ALPHA, BETA_BETA), Beta(BETA_BETA, BETA_ALPHA)
    x = leading(np.linspace(0.001, 0.999, 999))
    np.testing.assert_allclose(
        dist.cdf(x), 1 - mirror.cdf(1 - x), rtol=1e-10, atol=1e-14
    )
    np.testing.assert_allclose(dist.pdf(x), mirror.pdf(1 - x), rtol=1e-10)


# LogNormal


def test_lognormal_is_exponential_of_normal():
    """The logarithm of a LogNormal(mu, sigma) is N(mu, sigma): cdf(x) = Phi(ln x), pdf(x) = phi(ln x) / x, and icdf
    is the exponential of the icdf of the Normal."""
    mu, sigma = np.array([-1.0, 0.0, 0.5]), np.array([0.3, 1.0, 1.5])
    dist, normal = LogNormal(mu, sigma), Normal(mu, sigma)
    x = np.geomspace(1e-3, 50, 200)[:, None]
    p = np.linspace(0.001, 0.999, 199)[:, None]
    np.testing.assert_allclose(dist.cdf(x), normal.cdf(np.log(x)), rtol=1e-12)
    np.testing.assert_allclose(dist.pdf(x), normal.pdf(np.log(x)) / x, rtol=1e-12)
    np.testing.assert_allclose(dist.icdf(p), np.exp(normal.icdf(p)), rtol=1e-12)


def test_lognormal_scale_change():
    """exp(mu) is a scale: cdf(x) is the cdf of LogNormal(0, sigma) at x / exp(mu)."""
    mu, sigma = np.array([-1.0, 0.0, 0.5]), np.array([0.3, 0.5, 1.0])
    x = np.geomspace(1e-3, 50, 200)[:, None]
    np.testing.assert_allclose(
        LogNormal(mu, sigma).cdf(x),
        LogNormal(0.0, sigma).cdf(x / np.exp(mu)),
        rtol=1e-12,
        atol=1e-15,
    )


# LogLogistic


def test_loglogistic_median_and_inversion():
    """alpha is the median, and 1 / X follows LogLogistic(1 / alpha, beta): cdf(x) = 1 - cdf'(1 / x) and
    pdf(x) = pdf'(1 / x) / x^2."""
    alpha, beta = np.array([0.5, 1.0, 3.0]), np.array([0.7, 2.0, 6.0])
    dist, inverse = LogLogistic(alpha, beta), LogLogistic(1 / alpha, beta)
    np.testing.assert_allclose(dist.cdf(alpha), 0.5, rtol=1e-14)
    x = np.geomspace(1e-3, 50, 200)[:, None]
    np.testing.assert_allclose(
        dist.cdf(x), 1 - inverse.cdf(1 / x), rtol=1e-10, atol=1e-14
    )
    np.testing.assert_allclose(dist.pdf(x), inverse.pdf(1 / x) / x**2, rtol=1e-10)


def test_loglogistic_scale_change():
    """alpha is a scale: cdf(x) is the cdf of LogLogistic(1, beta) at x / alpha, and icdf is multiplied by alpha."""
    alpha, beta = np.array([0.5, 1.0, 3.0]), np.array([0.7, 2.0, 6.0])
    dist, unit = LogLogistic(alpha, beta), LogLogistic(1.0, beta)
    x = np.geomspace(1e-3, 50, 200)[:, None]
    p = np.linspace(0.001, 0.999, 199)[:, None]
    np.testing.assert_allclose(dist.cdf(x), unit.cdf(x / alpha), rtol=1e-12)
    np.testing.assert_allclose(dist.icdf(p), alpha * unit.icdf(p), rtol=1e-12)


# KDE


def test_kde_is_mixture_of_normals():
    """The KDE is the average of the normal distributions centered on the samples with the kernel std, for pdf, cdf
    and cf, and has the moments of this mixture."""
    samples = np.array([[-1.0, 0.0, 2.0], [0.5, 0.0, 3.0], [2.0, 0.1, -1.0]])
    kernel_std = np.array([0.5, 1.0, 2.0])
    kde = KDEDistribution(samples, kernel_std)
    # One normal per sample, of shape (3 samples, 3 elements)
    kernels = Normal(samples, np.broadcast_to(kernel_std, samples.shape))
    x = np.linspace(-5, 5, 101)[:, None]
    t = np.linspace(-5, 5, 101)[:, None]
    for method, points in (("pdf", x), ("cdf", x), ("cf", t)):
        np.testing.assert_allclose(
            getattr(kde, method)(points),
            getattr(kernels, method)(points[:, None]).mean(axis=1),
            rtol=1e-12,
            atol=1e-15,
            err_msg=method,
        )
    # Mixture moments: mean of the means, and mean of the second moments minus the squared mean
    mean = samples.mean(axis=0)
    np.testing.assert_allclose(kde.mean, mean, rtol=1e-14)
    np.testing.assert_allclose(
        kde.var, (kernel_std**2 + samples**2).mean(axis=0) - mean**2, rtol=1e-12
    )


# Truncated


def test_truncated_without_bounds_is_baseline():
    """Infinite bounds leave the baseline unchanged, for pdf, cdf and icdf."""
    baseline = Normal(np.array([-1.0, 0.0, 2.0]), np.array([0.5, 1.0, 3.0]))
    truncated = TruncatedDistribution(baseline, Bounds())
    x = np.linspace(-10, 10, 201)[:, None]
    p = np.linspace(0.001, 0.999, 999)[:, None]
    for method, points in (("pdf", x), ("cdf", x), ("icdf", p)):
        np.testing.assert_array_equal(
            getattr(truncated, method)(points),
            getattr(baseline, method)(points),
            err_msg=method,
        )


def test_truncated_exponential_is_memoryless():
    """Exponential truncated to [s, inf) is the exponential shifted by s."""
    s = 1.5
    exponential = Exponential(np.array([0.5, 1.0, 2.0]))
    truncated = TruncatedDistribution(exponential, Bounds(s, np.inf))
    x = np.linspace(0, 10, 101)[:, None]
    p = np.linspace(0.001, 0.999, 999)[:, None]
    np.testing.assert_allclose(
        truncated.pdf(x + s), exponential.pdf(x), rtol=1e-12, atol=1e-15
    )
    np.testing.assert_allclose(
        truncated.cdf(x + s), exponential.cdf(x), rtol=1e-12, atol=1e-15
    )
    np.testing.assert_allclose(truncated.icdf(p), s + exponential.icdf(p), rtol=1e-12)


# Censored

CENSORED_BASELINE = Normal(np.array([-1.0, 0.0, 2.0]), np.array([0.5, 1.0, 3.0]))
CENSORED_LOWER, CENSORED_UPPER = -1.0, 1.0


def test_censored_cdf_has_atoms_at_bounds():
    """The cdf jumps from 0 to F(a) at the lower bound a, follows the baseline cdf F on [a, b), and jumps to 1
    at the upper bound b."""
    a, b = CENSORED_LOWER, CENSORED_UPPER
    censored = CensoredDistribution(CENSORED_BASELINE, Bounds(a, b))
    np.testing.assert_array_equal(censored.cdf(np.nextafter(a, -np.inf)), 0)
    x = np.linspace(a, b, 101)[:-1, None]
    np.testing.assert_array_equal(censored.cdf(x), CENSORED_BASELINE.cdf(x))
    np.testing.assert_array_equal(censored.cdf(b), 1)


def test_censored_samples_hit_bounds():
    """Samples equal the lower bound with probability F(a), and the upper bound with probability 1 - F(b), within
    5 standard errors."""
    n = 100_000
    a, b = CENSORED_LOWER, CENSORED_UPPER
    censored = CensoredDistribution(CENSORED_BASELINE, Bounds(a, b))
    samples = censored.sample(n, rng=0)
    for bound, atom in (
        (a, CENSORED_BASELINE.cdf(a)),
        (b, 1 - CENSORED_BASELINE.cdf(b)),
    ):
        np.testing.assert_array_less(
            np.abs((samples == bound).mean(axis=0) - atom),
            5 * np.sqrt(atom * (1 - atom) / n),
        )


# Affine transformation


def test_affine_negative_scale_keeps_atoms():
    """For a baseline with atoms, P(aX + b <= b) = 1 for a < 0: the cdf at an atom is 1, for a Dirac and at the
    bounds of a censored distribution."""
    flipped = AffineTransformationDistribution(Dirac(), loc=2.0, scale=-1.0)
    assert flipped.cdf(2.0) == 1.0
    assert flipped.cdf(np.nextafter(2.0, -np.inf)) == 0.0
    a, b = CENSORED_LOWER, CENSORED_UPPER
    censored = CensoredDistribution(Normal(0.0, 1.0), Bounds(a, b))
    flipped = AffineTransformationDistribution(censored, loc=0.0, scale=-1.0)
    # -X is censored on [-b, -a]: the atom at the lower bound -b has mass 1 - F(b)
    assert flipped.cdf(-b) == pytest.approx(1 - Normal(0.0, 1.0).cdf(b), abs=1e-15)
    assert flipped.cdf(-a) == 1.0


def test_affine_normal_is_normal():
    """a*Normal + b is a Normal of modified mean and var"""
    source, target = Normal(0, 1), Normal(5, 3)
    transformed = AffineTransformationDistribution(source, loc=5, scale=3)
    x = np.concatenate([[-1.0, 0.0], np.linspace(0.001, 0.999, 999), [1.0, 2.0]])
    p = np.linspace(0.0, 1.0, 1001)
    t = np.linspace(-5, 5, 101)[:, None]
    for method, points in (("pdf", x), ("cdf", x), ("icdf", p), ("cf", t)):
        np.testing.assert_allclose(
            getattr(transformed, method)(points),
            getattr(target, method)(points),
            rtol=1e-12,
            err_msg=method,
        )
    np.testing.assert_allclose(transformed.mean, target.mean, rtol=1e-15)
    np.testing.assert_allclose(transformed.var, target.var, rtol=1e-15)


# Mixture


def test_mixture_of_contiguous_uniforms_is_uniform():
    """The mixture of U[0, 1] and U[1, 2] with weights 0.5, 0.5 is U[0, 2]"""
    mixture = MixtureDistribution(
        [Uniform(), AffineTransformationDistribution(Uniform(), loc=1, scale=1)],
        [0.5, 0.5],
    )
    target = AffineTransformationDistribution(Uniform(), loc=0, scale=2)
    x = np.concatenate([[-1.0], np.linspace(0.0, 2.0, 2001), [3.0]])
    x_pdf = x[x != 1.0]
    t = np.linspace(-5, 5, 101)
    for method, points in (("pdf", x_pdf), ("cdf", x), ("cf", t)):
        np.testing.assert_allclose(
            getattr(mixture, method)(points),
            getattr(target, method)(points),
            rtol=1e-12,
            atol=1e-15,
            err_msg=method,
        )
    np.testing.assert_allclose(mixture.mean, target.mean, rtol=1e-15)
    np.testing.assert_allclose(mixture.var, target.var, rtol=1e-15)
