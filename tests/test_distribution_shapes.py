"""Broadcasting rule of the distributions: output shapes, output types and shape errors.

The public methods broadcast their argument with the distribution shape following numpy rules, see
docs/broadcasting.md. No computed value is checked here, see test_distribution_values.py.
"""

import numpy as np
import pytest
from conftest import X_KINDS, Built, make_input, x_shape_of

from stats_toolbox.condition.core import (
    Bounds,
    CensoredDistribution,
    TruncatedDistribution,
)
from stats_toolbox.core import Distribution
from stats_toolbox.non_parametric.core import KDEDistribution, LinearApproxDistribution
from stats_toolbox.numpy_engine.checks import BroadcastError, NumpyEngineError
from stats_toolbox.parametric.core import Parameters
from stats_toolbox.parametric.implem import Exponential, Normal

# Output shape is np.broadcast_shapes(x.shape, dist.shape)


@pytest.mark.parametrize("x_kind", X_KINDS)
def test_shape_matrix(built: Built, x_kind: str):
    rng = np.random.default_rng(1)
    x_shape = x_shape_of(x_kind, built.shape)
    out = np.broadcast_shapes(x_shape, built.shape)
    for method in built.case.methods:
        x = make_input(method, x_shape, rng)
        res = getattr(built.dist, method)(x)
        assert np.shape(res) == out, (method, x_shape)


# The output shape never depends on a coincidence of sizes


def test_size_coincidence_is_one_point_per_element():
    dist = Normal([0.0, 1.0, 2.0], 1.0)
    assert dist.pdf(np.zeros(3)).shape == (3,)
    with pytest.raises(BroadcastError):
        dist.pdf(np.zeros(5))


# Incompatible shapes


def test_incompatible_shapes_raise(built: Built):
    if built.shape == ():
        pytest.skip("any x broadcasts with a distribution of shape ()")
    x = np.zeros(7)
    for method in built.case.methods:
        with pytest.raises(BroadcastError) as info:
            getattr(built.dist, method)(x)
        assert str((7,)) in str(info.value)
        assert str(built.shape) in str(info.value)


# Scalar output for a scalar x on a distribution of shape ()


def test_scalar_output():
    assert isinstance(Normal(0, 1).pdf(0.0), np.float64)
    assert isinstance(Normal(0, 1).cf(0.5), np.complex128)
    res = Normal([0, 1], 1).pdf(0.0)
    assert isinstance(res, np.ndarray)
    assert res.shape == (2,)


def test_scalar_output_all_classes(built: Built):
    if built.shape != ():
        pytest.skip("scalar output only for a distribution of shape ()")
    for method in built.case.methods:
        assert np.isscalar(getattr(built.dist, method)(0.5)), method


# Output dtypes


def test_dtypes(built: Built):
    for method in built.case.methods:
        x = np.zeros(built.shape, dtype=np.int64)
        res = np.asarray(getattr(built.dist, method)(x))
        expected = np.complex128 if method == "cf" else np.float64
        assert res.dtype == expected, method


# Bounds of truncated and censored distributions


def test_truncated_linear_approx_with_bounds_of_shape_1():
    x_grid = np.linspace(-6, 6, 101)
    base = LinearApproxDistribution(())
    base.set_method("pdf", x_grid, Normal(0, 1).pdf(x_grid))
    base.set_method("cdf", x_grid, Normal(0, 1).cdf(x_grid))
    trunc = TruncatedDistribution(base, Bounds([-1.0], [1.0]))
    assert trunc.shape == (1,)
    assert trunc.pdf(0.0).shape == (1,)
    assert trunc.cdf(np.zeros((4, 1))).shape == (4, 1)


@pytest.mark.parametrize("cls", [TruncatedDistribution, CensoredDistribution])
def test_bounds_enlarge_scalar_baseline(cls):
    dist = cls(Normal(0, 1), Bounds([-1, -2, -3], 5))
    assert dist.shape == (3,)
    assert dist.cdf(0.0).shape == (3,)


def test_bounds_enlarge_batched_baseline():
    lower = np.array([[-1.0, -2.0, -3.0], [0.0, 0.5, 1.0]])
    dist = TruncatedDistribution(Normal([0.0, 1.0, 2.0], 1.0), Bounds(lower, 4.0))
    assert dist.shape == (2, 3)
    assert dist.cdf(np.zeros((6, 1, 1))).shape == (6, 2, 3)


@pytest.mark.parametrize("cls", [TruncatedDistribution, CensoredDistribution])
def test_incompatible_bounds_raise(cls):
    with pytest.raises(BroadcastError, match=r"\(2,\).*\(3,\)"):
        cls(Normal([0, 1, 2], 1), Bounds([-1, -2], 5))


def test_incompatible_lower_and_upper_raise():
    with pytest.raises(BroadcastError):
        Bounds([-1, -2], [1, 2, 3])


def test_censored_enlarged_kde_cannot_sample():
    kde = KDEDistribution(np.random.default_rng(0).normal(size=50), 0.5)
    with pytest.raises(NotImplementedError, match="enlarge"):
        CensoredDistribution(kde, Bounds([-1.0, -2.0], 1.0)).sample(10)
    # Same shape: clipped baseline samples, no ICDF needed
    assert CensoredDistribution(kde, Bounds(-1.0, 1.0)).sample(10).shape == (10,)


# Parameters, mean and var


def test_parameters_accept_lists_and_ints():
    dist = Normal([0, 1, 2], 1)
    assert dist.shape == (3,)
    assert dist.params.get("mean").dtype == np.float64
    assert dist.pdf(0.5).shape == (3,)
    assert Exponential([1, 2]).cf(0.5).shape == (2,)


def test_parameters_set_keeps_shape():
    params = Parameters({"mean": [0.0, 1.0], "std": 1.0})
    params.set("std", [2, 3])
    assert params.get("std").dtype == np.float64
    with pytest.raises(ValueError, match="shape"):
        params.set("mean", [0.0, 1.0, 2.0])
    with pytest.raises(ValueError, match="shape"):
        params.set("std", np.ones((4, 2)))
    # A refused change leaves the parameters as they were
    assert params.get("mean").shape == (2,)
    assert params.shape == (2,)


def test_linear_approx_properties_have_distribution_shape():
    dist = LinearApproxDistribution((3, 4))
    dist.set_property("mean", 1)
    dist.set_property("var", [1, 2, 3, 4])
    assert dist.mean.shape == (3, 4)
    assert dist.mean.dtype == np.float64
    assert dist.var.shape == (3, 4)
    with pytest.raises(NumpyEngineError):
        dist.set_property("mean", [1.0, 2.0])
    scalar = LinearApproxDistribution(())
    scalar.set_property("mean", 2)
    assert np.isscalar(scalar.mean)


def test_linear_approx_set_method_accepts_lists():
    dist = LinearApproxDistribution((2,))
    dist.set_method("cdf", [0, 1, 2], [[0, 0], [0.5, 0.2], [1, 1]])
    dist.set_method("cf", [-1, 0, 1], [[0.5, 0.5], [1, 1], [0.5, 0.5]])
    assert dist.cdf(0.5).shape == (2,)
    assert dist.cf(0.5).dtype == np.complex128
    with pytest.raises(ValueError, match="Unknown method"):
        dist.set_method("sf", [0, 1], [[0, 0], [1, 1]])


def test_mean_and_var_have_distribution_shape(built: Built):
    for name in ("mean", "var"):
        try:
            value = getattr(built.dist, name)
        except NotImplementedError:
            continue
        assert np.shape(value) == built.shape, name
        assert np.asarray(value).dtype == np.float64, name
        if built.shape == ():
            assert np.isscalar(value), name


@pytest.mark.parametrize(
    "dist", [Normal(0.0, [1.0, 2.0, 3.0]), Exponential(np.ones((3, 1)) * [1.0, 2.0])]
)
def test_parametric_mean_and_var_are_read_only(dist):
    for value in (dist.mean, dist.var):
        assert value.shape == dist.shape
        assert not value.flags.writeable


# Sampling


def test_sample_shape(built: Built):
    np.random.seed(3)
    assert built.dist.sample(7).shape == (7, *built.shape)


# x is never modified


def test_read_only_input(built: Built):
    out = (5, *built.shape)
    rng = np.random.default_rng(4)
    for method in built.case.methods:
        x = make_input(method, out, rng)
        x.flags.writeable = False
        before = x.copy()
        getattr(built.dist, method)(x)
        np.testing.assert_array_equal(x, before)


# Edge cases


def test_empty_input(built: Built):
    out = (0, *built.shape)
    for method in built.case.methods:
        res = getattr(built.dist, method)(np.zeros(out))
        assert np.shape(res) == out, method


class _SmallOutput(Distribution):
    """Test distribution whose private methods return a shape smaller than the output shape"""

    shape = (3,)
    mean = 0.0
    var = 1.0

    def _pdf(self, x):
        return np.float64(1.0)

    def _cdf(self, x):
        return np.full(3, 0.5)

    def _icdf(self, x):
        return x  # read-only view of the input

    def _cf(self, t):
        raise NotImplementedError


def test_evaluate_safety_net():
    dist = _SmallOutput()
    res = dist.pdf(np.zeros((5, 1)))
    assert res.shape == (5, 3)
    assert res.flags.writeable
    res = dist.cdf(np.zeros((5, 1)))
    assert res.shape == (5, 3)
    assert res.flags.writeable
    res = dist.icdf(0.5)
    assert res.shape == (3,)
    assert res.flags.writeable
