"""
Mathematical properties specific to each copula, or to the objects built on them.
"""

import numpy as np
from scipy.stats import multivariate_normal

from stats_toolbox.copula import (
    ClaytonCopula,
    GaussianCopula,
    IndependenceCopula,
    JointDistribution,
)
from stats_toolbox.distribution import Normal


def test_gaussian_with_identity_corr_is_the_independence_copula():
    u = np.random.default_rng(0).uniform(0.05, 0.95, size=(3, 50))
    gaussian = GaussianCopula(np.eye(3))
    np.testing.assert_allclose(
        gaussian.pdf(u), IndependenceCopula(3).pdf(u), rtol=1e-12
    )
    np.testing.assert_allclose(gaussian.kendall_tau, np.eye(3), atol=1e-12)


def test_clayton_with_tiny_theta_is_close_to_independence():
    """C = (sum u_i^-theta - d + 1)^(-1/theta) tends to prod u_i when theta tends to 0."""
    u = np.random.default_rng(0).uniform(0.05, 0.95, size=(3, 50))
    np.testing.assert_allclose(
        ClaytonCopula(1e-8, 3).cdf(u), IndependenceCopula(3).cdf(u), atol=1e-6
    )


def test_gaussian_joint_matches_the_multivariate_normal():
    """A gaussian copula with normal marginals is a multivariate normal, of covariance D R D."""
    corr = np.array([[1.0, 0.6, -0.2], [0.6, 1.0, 0.3], [-0.2, 0.3, 1.0]])
    mu = np.array([1.0, -2.0, 0.5])
    sigma = np.array([0.5, 2.0, 1.5])
    joint = JointDistribution(
        GaussianCopula(corr), [Normal(m, s) for m, s in zip(mu, sigma)]
    )
    x = np.random.default_rng(0).normal(mu[:, None], sigma[:, None], size=(3, 20))
    expected = multivariate_normal(mu, sigma[:, None] * corr * sigma).pdf(x.T)
    np.testing.assert_allclose(joint.pdf(x), expected, rtol=1e-10)
