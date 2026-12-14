"""
Properties true for every copula of the catalogue: uniform margins, Kendall's tau, boundary conventions, Fréchet
bounds, normalisation of the density.
"""

import numpy as np
import pytest
from copula_cases import case_ids, case_params
from scipy.stats import kendalltau

PARAMS = case_params()
IDS = case_ids()
CDF_PARAMS = [p for p in PARAMS if p[0].has_cdf(p[1])]
CDF_IDS = [i for p, i in zip(PARAMS, IDS) if p[0].has_cdf(p[1])]
D2 = [p for p in PARAMS if p[2] == 2]
D2_IDS = [i for p, i in zip(PARAMS, IDS) if p[2] == 2]
CDF_D2 = [p for p in D2 if p[0].has_cdf(p[1])]
CDF_D2_IDS = [i for p, i in zip(D2, D2_IDS) if p[0].has_cdf(p[1])]

N = 20_000


@pytest.mark.parametrize("case, shape, dim", PARAMS, ids=IDS)
def test_samples_have_uniform_margins(case, shape, dim):
    """Mean 1/2 and variance 1/12, within 5 standard errors (of the mean: sqrt(1/12/n); of the variance of a
    uniform: sqrt((1/80 - 1/144) / n))."""
    u = case.build(shape, dim).sample(N, rng=0)
    assert np.all((u > 0) & (u < 1))
    se_mean = np.sqrt(1 / 12 / N)
    se_var = np.sqrt((1 / 80 - 1 / 144) / N)
    assert np.all(np.abs(u.mean(axis=1) - 0.5) < 5 * se_mean)
    assert np.all(np.abs(u.var(axis=1) - 1 / 12) < 5 * se_var)


@pytest.mark.parametrize("case, shape, dim", PARAMS, ids=IDS)
def test_empirical_kendall_tau(case, shape, dim):
    cop = case.build(shape, dim)
    u = cop.sample(N, rng=1)
    tau = cop.kendall_tau
    for idx in np.ndindex(*shape):
        emp = kendalltau(u[(0, slice(None), *idx)], u[(1, slice(None), *idx)])[0]
        assert abs(emp - tau[(0, 1, *idx)]) < 0.02


@pytest.mark.parametrize("case, shape, dim", PARAMS, ids=IDS)
def test_pdf_is_zero_outside_the_open_cube(case, shape, dim):
    cop = case.build(shape, dim)
    for value in [0.0, 1.0, -0.3, 1.7]:
        for coord in range(dim):
            u = np.full((dim, *shape), 0.4)
            u[coord] = value
            assert np.all(cop.pdf(u) == 0.0)


@pytest.mark.parametrize("case, shape, dim", CDF_PARAMS, ids=CDF_IDS)
def test_cdf_margins_and_zero(case, shape, dim):
    cop = case.build(shape, dim)
    rng = np.random.default_rng(3)
    v = rng.uniform(0.05, 0.95, size=shape)
    for j in range(dim):
        u = np.ones((dim, *shape))
        u[j] = v
        np.testing.assert_allclose(cop.cdf(u), v, rtol=1e-12)
        u = rng.uniform(0.05, 0.95, size=(dim, *shape))
        u[j] = 0.0
        assert np.all(cop.cdf(u) == 0.0)


@pytest.mark.parametrize("case, shape, dim", CDF_PARAMS, ids=CDF_IDS)
def test_cdf_frechet_bounds(case, shape, dim):
    cop = case.build(shape, dim)
    u = np.random.default_rng(4).uniform(size=(dim, 500, *shape))
    c = cop.cdf(u)
    lower = np.maximum(u.sum(axis=0) - dim + 1, 0.0)
    upper = u.min(axis=0)
    assert np.all(c >= lower - 1e-12)
    assert np.all(c <= upper + 1e-12)


@pytest.mark.parametrize("case, shape, dim", D2, ids=D2_IDS)
def test_pdf_integrates_to_one(case, shape, dim):
    """Trapezoid rule on a 400x400 grid of (1e-4, 1-1e-4). The grid is regular, so the rule is accurate to the
    curvature of c on the interior, but the density may diverge in the corners (Clayton, Gaussian with a strong
    correlation): the mass cut off by the margin and the quadrature error there are of order 1e-2, hence the
    tolerance."""
    cop = case.build(shape, dim)
    g = np.linspace(1e-4, 1 - 1e-4, 400)
    uu = np.stack(np.meshgrid(g, g, indexing="ij"))
    uu = uu.reshape(2, 400, 400, *[1] * len(shape))
    c = cop.pdf(uu)
    total = np.trapezoid(np.trapezoid(c, g, axis=1), g, axis=0)
    np.testing.assert_allclose(total, 1.0, atol=2e-2)


@pytest.mark.parametrize("case, shape, dim", CDF_D2, ids=CDF_D2_IDS)
def test_pdf_is_the_cross_derivative_of_the_cdf(case, shape, dim):
    """Central finite differences of step h: error of order h^2 on the derivatives, and eps/h^2 from rounding."""
    cop = case.build(shape, dim)
    h = 1e-4
    u = np.random.default_rng(5).uniform(0.2, 0.8, size=(2, 10, *shape))

    def c(a, b):
        return cop.cdf(np.stack([u[0] + a, u[1] + b]))

    cross = (c(h, h) - c(h, -h) - c(-h, h) + c(-h, -h)) / (4 * h * h)
    np.testing.assert_allclose(cross, cop.pdf(u), rtol=1e-4, atol=1e-5)
