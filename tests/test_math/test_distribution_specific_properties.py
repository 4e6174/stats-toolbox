"""
Specific properties of each distribution: the identity that defines it, or a known limit case.

Tested on small explicit parameters, without the catalog of conftest.
"""

import numpy as np

from stats_toolbox.distribution import (
    Beta,
    Exponential,
    Gamma,
    KDEDistribution,
    LinearApproxDistribution,
    Normal,
    Uniform,
)
from stats_toolbox.distribution.special.affine import AffineTransformationDistribution
from stats_toolbox.distribution.special.bounds import (
    Bounds,
    CensoredDistribution,
    TruncatedDistribution,
)
from stats_toolbox.distribution.special.mixture import MixtureDistribution


def leading(values) -> np.ndarray:
    """Points on a leading axis, shared by all the elements of a distribution of two dimensions"""
    return np.asarray(values, dtype=np.float64).reshape(-1, 1, 1)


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


# LinearApprox


def test_linear_approx_of_uniform_is_exact():
    """Built on a grid of Uniform, whose cdf and icdf are linear, the approximation coincides with Uniform
    everywhere: the cdf is extrapolated and clipped to [0, 1], and the pdf is 0 outside the grid."""
    uniform = Uniform()
    grid = np.linspace(0, 1, 5)
    dist = LinearApproxDistribution(())
    for method in ("pdf", "cdf", "icdf"):
        dist.set_method(method, grid, getattr(uniform, method)(grid))
    x = np.concatenate([[-10.0, -1.0], np.linspace(0, 1, 101), [2.0, 10.0]])
    p = np.linspace(0, 1, 101)
    for method, points in (("pdf", x), ("cdf", x), ("icdf", p)):
        np.testing.assert_allclose(
            getattr(dist, method)(points),
            getattr(uniform, method)(points),
            rtol=1e-14,
            atol=1e-15,
            err_msg=method,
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
    # sample draws from the global numpy generator
    np.random.seed(0)
    samples = censored.sample(n)
    for bound, atom in (
        (a, CENSORED_BASELINE.cdf(a)),
        (b, 1 - CENSORED_BASELINE.cdf(b)),
    ):
        np.testing.assert_array_less(
            np.abs((samples == bound).mean(axis=0) - atom),
            5 * np.sqrt(atom * (1 - atom) / n),
        )


# Affine transformation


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
