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


def test_gaussian_cdf_matches_the_orthant_probabilities():
    """At u = 1/2, C is the probability of the negative orthant: 1/4 + arcsin(rho) / (2 pi) in dimension 2, and
    1/8 + (arcsin(rho_12) + arcsin(rho_13) + arcsin(rho_23)) / (4 pi) in dimension 3. The accuracy of scipy is of
    the order of 1e-5, hence the tolerance."""
    for rho in [-0.7, 0.0, 0.3, 0.95]:
        np.testing.assert_allclose(
            GaussianCopula([[1.0, rho], [rho, 1.0]]).cdf([0.5, 0.5]),
            0.25 + np.arcsin(rho) / (2 * np.pi),
            atol=1e-5,
        )
    r12, r13, r23 = 0.5, 0.3, -0.2
    corr = [[1.0, r12, r13], [r12, 1.0, r23], [r13, r23, 1.0]]
    expected = 1 / 8 + (np.arcsin(r12) + np.arcsin(r13) + np.arcsin(r23)) / (4 * np.pi)
    np.testing.assert_allclose(
        GaussianCopula(corr).cdf([0.5, 0.5, 0.5]), expected, atol=1e-5
    )


def test_gaussian_cdf_independence_edges_and_determinism():
    """R = I gives the product, a coordinate at 0 gives exactly 0, a coordinate at 1 drops out, and two calls give
    the same values although the algorithm of scipy is random."""
    u = np.random.default_rng(1).uniform(size=(3, 20))
    cop = GaussianCopula(np.eye(3))
    np.testing.assert_allclose(cop.cdf(u), u.prod(axis=0), atol=1e-5)
    np.testing.assert_array_equal(cop.cdf(u), cop.cdf(u))
    cop = GaussianCopula([[1.0, 0.5], [0.5, 1.0]])
    np.testing.assert_array_equal(
        cop.cdf([[0.0, 0.4, 1.0], [0.3, 1.0, 0.7]]), [0.0, 0.4, 0.7]
    )


def test_gaussian_cdf_of_a_batch_is_the_cdf_of_each_element():
    """Each element of a batch gets its own correlation, also when an axis of size 1 of the copula is broadcast
    against a larger axis of the points."""
    rhos = [0.5, -0.5, 0.8]
    corr = np.array([[[1.0, r], [r, 1.0]] for r in rhos])  # (3, 2, 2)
    batch = GaussianCopula(np.moveaxis(corr, 0, -1))  # (2, 2, 3)
    u = np.random.default_rng(2).uniform(0.1, 0.9, size=(2, 4, 3))
    expected = np.stack(
        [GaussianCopula(corr[k]).cdf(u[:, :, k]) for k in range(3)], axis=-1
    )
    np.testing.assert_array_equal(batch.cdf(u), expected)

    single = GaussianCopula(np.array([[[1.0], [0.5]], [[0.5], [1.0]]]))  # shape (1,)
    np.testing.assert_array_equal(
        single.cdf(u[:, :, :1].repeat(5, axis=2)),
        np.repeat(GaussianCopula(corr[0]).cdf(u[:, :, 0])[:, None], 5, axis=1),
    )
