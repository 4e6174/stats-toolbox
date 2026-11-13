"""Properties proper to one parametric distribution.

The properties shared by all the distributions are checked in test_distribution_properties_general.py, on
parameters for which the pdf is smooth. This file checks the relations of each distribution with other
distributions or with itself (special parameters, memorylessness, scale change, stability under sum, symmetry),
including shapes below 1.
"""

import numpy as np

from stats_toolbox.parametric.implem import Beta, Exponential, Gamma, Normal, Uniform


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
