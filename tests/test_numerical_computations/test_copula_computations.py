"""
Values of the copulas against a reference.
"""

import numpy as np

from stats_toolbox.copula import ClaytonCopula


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
