"""
Values of the copulas against a reference.
"""

import numpy as np

from stats_toolbox.copula import ClaytonCopula, GaussianCopula, pseudo_observations


def test_clayton_pdf_matches_the_closed_form_in_dim_2():
    theta = np.array([0.5, 2.0, 5.0])
    u, v = np.random.default_rng(0).uniform(0.05, 0.95, size=(2, 10, 1))
    expected = (
        (1 + theta)
        * (u * v) ** (-1 - theta)
        * (u**-theta + v**-theta - 1) ** (-2 - 1 / theta)
    )
    np.testing.assert_allclose(
        ClaytonCopula(theta, 2).pdf(np.stack([u, v])), expected, rtol=1e-12
    )


def test_gaussian_kendall_tau_formula():
    rho = 0.6
    tau = GaussianCopula([[1.0, rho], [rho, 1.0]]).kendall_tau
    np.testing.assert_allclose(tau[0, 1], 2 / np.pi * np.arcsin(rho))
    np.testing.assert_allclose(np.diag(tau), 1.0)


def test_pseudo_observations_ranks():
    samples = np.array([[3.0, 1.0, 2.0, 5.0], [10.0, 40.0, 30.0, 20.0]])
    np.testing.assert_allclose(
        pseudo_observations(samples),
        np.array([[3, 1, 2, 4], [1, 4, 3, 2]]) / 5,
    )


def test_pseudo_observations_ties_get_the_mean_rank():
    samples = np.array([[1.0, 2.0, 2.0, 3.0], [5.0, 5.0, 5.0, 5.0]])
    np.testing.assert_allclose(
        pseudo_observations(samples),
        np.array([[1, 2.5, 2.5, 4], [2.5, 2.5, 2.5, 2.5]]) / 5,
    )
