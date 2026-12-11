"""
Identities specific to each copula.
"""

import numpy as np

from stats_toolbox.copula import ClaytonCopula, GaussianCopula, IndependenceCopula


def test_gaussian_with_identity_corr_is_the_independence_copula():
    u = np.random.default_rng(0).uniform(0.05, 0.95, size=(3, 50))
    gaussian = GaussianCopula(np.eye(3))
    np.testing.assert_allclose(
        gaussian.pdf(u), IndependenceCopula(3).pdf(u), rtol=1e-12
    )
    np.testing.assert_allclose(gaussian.kendall_tau, np.eye(3), atol=1e-12)


def test_gaussian_kendall_tau_formula():
    rho = 0.6
    tau = GaussianCopula([[1.0, rho], [rho, 1.0]]).kendall_tau
    np.testing.assert_allclose(tau[0, 1], 2 / np.pi * np.arcsin(rho))
    np.testing.assert_allclose(np.diag(tau), 1.0)


def test_clayton_with_tiny_theta_is_close_to_independence():
    """C = (sum u_i^-theta - d + 1)^(-1/theta) tends to prod u_i when theta tends to 0."""
    u = np.random.default_rng(0).uniform(0.05, 0.95, size=(3, 50))
    np.testing.assert_allclose(
        ClaytonCopula(1e-8, 3).cdf(u), IndependenceCopula(3).cdf(u), atol=1e-6
    )
