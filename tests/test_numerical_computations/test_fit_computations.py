"""
Values of the fits: estimators against their definition.
"""

import numpy as np
from scipy.special import ndtri

from stats_toolbox.copula import ClaytonCopula, GaussianCopula
from stats_toolbox.distribution import Exponential, KDEDistribution, LogNormal, Normal


def test_normal_fit_is_maximum_likelihood():
    """The fitted Normal has the empirical mean and the biased empirical std, and maximizes the log-likelihood:
    the likelihood is lower at nearby parameters."""
    samples = np.random.default_rng(0).normal([[1.0, -2.0]], [[0.5, 3.0]], (50, 2))
    fitted = Normal().fit(samples)
    assert fitted.is_fitted
    np.testing.assert_allclose(fitted.mean, samples.mean(axis=0), rtol=1e-14)
    np.testing.assert_allclose(fitted.var, samples.var(axis=0), rtol=1e-14)

    def log_likelihood(dist):
        return np.log(dist.pdf(samples)).sum(axis=0)

    for dmean, dstd in ((0.05, 0.0), (-0.05, 0.0), (0.0, 0.05), (0.0, -0.05)):
        nearby = Normal(fitted.mean + dmean, np.sqrt(fitted.var) + dstd)
        assert (log_likelihood(fitted) > log_likelihood(nearby)).all()


def test_exponential_fit_is_maximum_likelihood():
    """The fitted Exponential has the empirical mean, and maximizes the log-likelihood: the likelihood is lower at
    nearby parameters."""
    samples = np.random.default_rng(0).exponential([[0.5, 3.0]], (50, 2))
    fitted = Exponential().fit(samples)
    assert fitted.is_fitted
    np.testing.assert_allclose(fitted.mean, samples.mean(axis=0), rtol=1e-14)

    def log_likelihood(dist):
        return np.log(dist.pdf(samples)).sum(axis=0)

    for dmean in (0.05, -0.05):
        nearby = Exponential(fitted.mean + dmean)
        assert (log_likelihood(fitted) > log_likelihood(nearby)).all()


def test_lognormal_fit_is_maximum_likelihood():
    """The fitted LogNormal has the mean and the biased std of the log of the samples, and maximizes the
    log-likelihood: the likelihood is lower at nearby parameters."""
    samples = np.random.default_rng(0).lognormal([[1.0, -2.0]], [[0.5, 1.5]], (50, 2))
    fitted = LogNormal().fit(samples)
    assert fitted.is_fitted
    np.testing.assert_allclose(
        fitted.params.get("mu"), np.log(samples).mean(axis=0), rtol=1e-14
    )
    np.testing.assert_allclose(
        fitted.params.get("sigma"), np.log(samples).std(axis=0), rtol=1e-14
    )

    def log_likelihood(dist):
        return np.log(dist.pdf(samples)).sum(axis=0)

    mu, sigma = fitted.params.get("mu"), fitted.params.get("sigma")
    for dmu, dsigma in ((0.05, 0.0), (-0.05, 0.0), (0.0, 0.05), (0.0, -0.05)):
        nearby = LogNormal(mu + dmu, sigma + dsigma)
        assert (log_likelihood(fitted) > log_likelihood(nearby)).all()


def test_kde_fit_uses_scotts_rule():
    """Without kernel_std, the bandwidth is 1.06 * s * n^(-1/5), and fit gives the same KDE as the constructor."""
    samples = np.random.default_rng(0).normal(size=(40, 3))
    expected = 1.06 * samples.std(axis=0, ddof=1) * 40 ** (-1 / 5)
    fitted = KDEDistribution().fit(samples)
    np.testing.assert_allclose(fitted.kernel_std, expected, rtol=1e-14)
    np.testing.assert_array_equal(
        fitted.pdf(0.3), KDEDistribution(samples, expected).pdf(0.3)
    )
    np.testing.assert_array_equal(
        KDEDistribution(samples).kernel_std, fitted.kernel_std
    )


def test_kde_fast_estimate_matches_exact_kde():
    """On asymmetric samples (a wrap-around of the pdf would show), with a bandwidth per element, the pdf, cdf and
    cf of the fast estimate are close to the exact ones of the KDE, and mean and var are equal. Measured, at 10
    points per bandwidth: 4e-4 on the pdf (max 0.6), 1.7e-4 on the cdf, 1.8e-4 on the cf."""
    samples = np.random.default_rng(0).lognormal(size=(2000, 2))
    kde = KDEDistribution(samples, [0.2, 0.4])
    estimate = kde.fast_estimate()
    x, t = np.linspace(0, 8, 300)[:, None], np.linspace(-10, 10, 101)[:, None]
    np.testing.assert_allclose(estimate.pdf(x), kde.pdf(x), rtol=0, atol=1e-3)
    np.testing.assert_allclose(estimate.cdf(x), kde.cdf(x), rtol=0, atol=5e-4)
    np.testing.assert_allclose(estimate.cf(t), kde.cf(t), rtol=0, atol=5e-4)
    np.testing.assert_allclose(estimate.mean, kde.mean, rtol=1e-14)
    np.testing.assert_allclose(estimate.var, kde.var, rtol=1e-14)


def test_gaussian_copula_fit_is_correlation_of_normal_scores():
    """The fitted correlation is the empirical correlation of the normal scores of each element, and it is close
    to the true one on a large sample."""
    rng = np.random.default_rng(0)
    true_corr = np.array(
        [[[1.0, 0.7], [0.7, 1.0]], [[1.0, -0.3], [-0.3, 1.0]]]
    )  # (2, 2, 2): first matrix is the first element
    corr = np.moveaxis(true_corr, 0, -1)  # (2, 2, 2) with the batch axis last
    samples = GaussianCopula(corr).sample(20000, rng=rng)  # (2, n, 2)
    fitted = GaussianCopula().fit(samples)
    assert fitted.is_fitted
    assert fitted.shape == (2,)
    for k in range(2):
        np.testing.assert_allclose(
            fitted.corr[:, :, k], np.corrcoef(ndtri(samples[:, :, k])), rtol=1e-12
        )
    np.testing.assert_allclose(fitted.corr, corr, atol=0.02)


def test_clayton_copula_fit_inverts_kendall_tau():
    """On explicit samples with a known tau, theta = 2 tau / (1 - tau): tau = 2/3 gives 4 and tau = 1/3 gives 1.
    On a large Clayton sample, the fit is close to the true theta."""
    # 4 points per element, shape (dim=2, n=4, 2): 1 discordant pair out of 6, then 2 out of 6
    x = [0.1, 0.2, 0.3, 0.4]
    samples = np.stack(
        [
            np.stack([x, [0.1, 0.3, 0.2, 0.4]], axis=0),
            np.stack([x, [0.2, 0.1, 0.4, 0.3]], axis=0),
        ],
        axis=-1,
    )
    fitted = ClaytonCopula().fit(samples)
    assert fitted.is_fitted
    np.testing.assert_allclose(fitted.theta, [4.0, 1.0], rtol=1e-12)

    theta = np.array([0.5, 2.0, 6.0])
    large = ClaytonCopula(theta, dim=3).sample(5000, rng=np.random.default_rng(0))
    np.testing.assert_allclose(ClaytonCopula().fit(large).theta, theta, rtol=0.1)
