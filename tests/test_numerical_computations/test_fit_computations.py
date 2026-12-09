"""
Values of the fits: estimators against their definition.
"""

import numpy as np
import pytest

from stats_toolbox.distribution import Exponential, KDEDistribution, LogNormal, Normal
from stats_toolbox.errors import NotFittedError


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


def test_unfitted_distribution_raises_until_fit():
    """An empty distribution raises NotFittedError on every public operation, and none after fit. Tested on a
    Normal, the check being shared by all the distributions that can be fitted."""
    dist = Normal()
    assert not dist.is_fitted
    operations = [
        lambda: dist.pdf(0.0),
        lambda: dist.cdf(0.0),
        lambda: dist.icdf(0.5),
        lambda: dist.cf(0.0),
        lambda: dist.sample(3),
        lambda: dist.shape,
        lambda: dist.mean,
        lambda: dist.var,
    ]
    for operation in operations:
        with pytest.raises(NotFittedError):
            operation()

    dist.fit(np.arange(5.0))
    assert dist.is_fitted
    for operation in operations:
        operation()
