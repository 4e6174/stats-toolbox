"""
Interface of the copulas: shapes, types and errors.
"""

import numpy as np
import pytest
from copula_cases import case_ids, case_params

from stats_toolbox.copula import (
    ClaytonCopula,
    Copula,
    GaussianCopula,
    IndependenceCopula,
)
from stats_toolbox.errors import (
    BroadcastError,
    InvalidArgumentError,
    ShapeError,
    UnsupportedOperationError,
)

PARAMS = case_params()
IDS = case_ids()


@pytest.mark.parametrize("case, shape, dim", PARAMS, ids=IDS)
def test_shape_and_dim(case, shape, dim):
    cop = case.build(shape, dim)
    assert isinstance(cop, Copula)
    assert cop.shape == shape
    assert cop.dim == dim
    assert f"dim {dim}" in repr(cop)


@pytest.mark.parametrize("case, shape, dim", PARAMS, ids=IDS)
@pytest.mark.parametrize("method", ["pdf", "cdf"])
def test_output_shape(case, shape, dim, method):
    """The output has the shape broadcast(rest, shape), a numpy scalar if it is ()."""
    if method == "cdf" and not case.has_cdf:
        pytest.skip("no cdf")
    cop = case.build(shape, dim)
    fn = getattr(cop, method)
    rng = np.random.default_rng(1)
    for rest, expected in [
        ((), shape),
        (shape, shape),
        ((7, *[1] * len(shape)), (7, *shape)),
    ]:
        out = fn(rng.uniform(0.1, 0.9, size=(dim, *rest)))
        assert np.shape(out) == expected
        if expected == ():
            assert isinstance(out, np.generic)
        else:
            assert out.flags.writeable


@pytest.mark.parametrize("case, shape, dim", PARAMS, ids=IDS)
def test_sample_shapes(case, shape, dim):
    cop = case.build(shape, dim)
    assert cop.sample(5, rng=0).shape == (dim, 5, *shape)
    big = (2, *shape)
    assert cop.sample_broadcast(5, big, rng=0).shape == (dim, 5, *big)
    np.testing.assert_array_equal(cop.sample(5, rng=0), cop.sample(5, rng=0))


@pytest.mark.parametrize("case, shape, dim", PARAMS, ids=IDS)
def test_kendall_tau_shape_and_read_only(case, shape, dim):
    tau = case.build(shape, dim).kendall_tau
    assert tau.shape == (dim, dim, *shape)
    assert tau.dtype == np.float64
    assert not tau.flags.writeable


@pytest.mark.parametrize("case, shape, dim", PARAMS, ids=IDS)
def test_batched_element_equals_single_element(case, shape, dim):
    """An element of a batch gives the same pdf as the copula built alone."""
    if shape == ():
        pytest.skip("not batched")
    params = case.make_params(np.random.default_rng(0), shape, dim)
    cop = case.factory(params)
    u = np.random.default_rng(2).uniform(0.1, 0.9, size=(dim, *shape))
    out = cop.pdf(u)
    for j in range(shape[0]):
        single = case.factory(
            {
                k: (v[..., j] if k == "corr" else v[j])
                if isinstance(v, np.ndarray) and v.ndim
                else v
                for k, v in params.items()
            }
        )
        np.testing.assert_allclose(single.pdf(u[:, j]), out[j])


@pytest.mark.parametrize("case, shape, dim", PARAMS, ids=IDS)
def test_wrong_dimension_axis(case, shape, dim):
    cop = case.build(shape, dim)
    for bad in [np.ones(()), np.ones((dim + 1, *shape)), np.ones((2, dim))]:
        if bad.shape[:1] == (dim,):
            continue
        with pytest.raises(ShapeError):
            cop.pdf(bad)
        with pytest.raises(ShapeError):
            cop.cdf(bad)


@pytest.mark.parametrize("case, shape, dim", PARAMS, ids=IDS)
def test_incompatible_batch(case, shape, dim):
    if shape == ():
        pytest.skip("every shape is compatible with ()")
    cop = case.build(shape, dim)
    with pytest.raises(BroadcastError):
        cop.pdf(np.full((dim, 5), 0.5))
    with pytest.raises(ShapeError):
        cop.sample_broadcast(3, (5,))


@pytest.mark.parametrize("dim", [1, 0, -2, 2.5, "2", None, True])
def test_independence_invalid_dim(dim):
    with pytest.raises(InvalidArgumentError):
        IndependenceCopula(dim)


def _valid_corr():
    return np.array([[1.0, 0.5], [0.5, 1.0]])


@pytest.mark.parametrize(
    "corr, error",
    [
        (np.ones((2, 3)), ShapeError),
        (np.array([[1.0, 0.5], [0.4, 1.0]]), InvalidArgumentError),
        (np.array([[2.0, 0.5], [0.5, 1.0]]), InvalidArgumentError),
        (np.array([[1.0, 1.5], [1.5, 1.0]]), InvalidArgumentError),
    ],
    ids=["not square", "not symmetric", "diagonal not 1", "not positive definite"],
)
def test_gaussian_invalid_corr(corr, error):
    with pytest.raises(error):
        GaussianCopula(corr)


def test_gaussian_cdf_is_unsupported():
    with pytest.raises(UnsupportedOperationError):
        GaussianCopula(_valid_corr()).cdf(np.array([0.3, 0.4]))


def test_gaussian_corr_is_read_only_and_copied():
    source = _valid_corr()
    cop = GaussianCopula(source)
    assert not cop.corr.flags.writeable
    with pytest.raises(ValueError):
        cop.corr[0, 1] = 0.0
    source[0, 1] = source[1, 0] = 0.0
    assert cop.corr[0, 1] == 0.5


@pytest.mark.parametrize("theta", [0.0, -1.0, np.nan, np.inf])
def test_clayton_invalid_theta(theta):
    with pytest.raises(InvalidArgumentError):
        ClaytonCopula(theta, 2)


@pytest.mark.parametrize("dim", [1, 2.5])
def test_clayton_invalid_dim(dim):
    with pytest.raises(InvalidArgumentError):
        ClaytonCopula(1.0, dim)


def test_clayton_theta_is_read_only_and_copied():
    source = np.array([1.0, 2.0])
    cop = ClaytonCopula(source, 2)
    assert not cop.theta.flags.writeable
    source[0] = 5.0
    assert cop.theta[0] == 1.0
