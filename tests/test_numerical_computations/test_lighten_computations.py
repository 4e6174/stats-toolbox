"""
Lighten keeps nothing of the distribution it approximates: no delegation, and a snapshot.
"""

import numpy as np

from stats_toolbox.distribution import (
    KDEDistribution,
    Normal,
    PlaceholderDistribution,
    lighten,
)


def test_lightened_distribution_does_not_call_the_original():
    """Every method of the result is an interpolation: the cdf of the placeholder is not called again."""
    normal = Normal(0.0, 1.0)
    calls = 0

    def cdf(x):
        nonlocal calls
        calls += 1
        return normal.cdf(x)

    placeholder = PlaceholderDistribution(())
    placeholder.set_method("cdf", cdf)
    light = lighten(placeholder)

    n_calls = calls
    assert n_calls > 0
    for method in (light.pdf, light.cdf, light.icdf, light.cf):
        method(0.3)
    light.sample(5)
    assert calls == n_calls


def test_lightened_distribution_is_a_snapshot():
    """A new fit of the original distribution is not followed by the lightened one."""
    rng = np.random.default_rng(0)
    kde = KDEDistribution(rng.normal(size=50), 0.3)
    light = lighten(kde)
    x = np.linspace(-3.0, 3.0, 7)
    before = light.cdf(x), light.pdf(x), light.mean, light.var

    kde.fit(rng.normal(5.0, 2.0, size=50), 0.5)

    for old, new in zip(before, (light.cdf(x), light.pdf(x), light.mean, light.var)):
        np.testing.assert_array_equal(old, new)
