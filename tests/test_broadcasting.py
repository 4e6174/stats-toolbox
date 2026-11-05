"""Broadcasting rule of the public methods of distributions (specs-broadcasting.md, sections 1 and 9)."""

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


def _expect_engine_limits(request, built: Built, out: tuple, empty: bool = False):
    """Mark the cases that depend on the LinearInterpolator engine, fixed by lots 3 and 4"""
    if not built.case.linear_engine or built.shape == ():
        return
    if len(out) > len(built.shape) + 1:
        # Several leading axes: adapter of LinearApproxDistribution (lot 4)
        request.applymarker(
            pytest.mark.xfail(strict=True, raises=NumpyEngineError, reason="lot 4")
        )
    elif empty and built.case.per_element_grid:
        # Empty values on a per-element grid: count_lower_grid_points (lot 3)
        request.applymarker(
            pytest.mark.xfail(strict=True, raises=ValueError, reason="lot 3")
        )


def _methods(built: Built):
    return built.case.methods


# 1. Shape matrix (I1)


@pytest.mark.parametrize("x_kind", X_KINDS)
def test_shape_matrix(request, built: Built, x_kind: str):
    rng = np.random.default_rng(1)
    x_shape = x_shape_of(x_kind, built.shape)
    out = np.broadcast_shapes(x_shape, built.shape)
    _expect_engine_limits(request, built, out)
    for method in _methods(built):
        x = make_input(method, x_shape, rng)
        res = getattr(built.dist, method)(x)
        assert np.shape(res) == out, (method, x_shape)


# 2. Values: res[i, j] is element j evaluated at x[i, j]


@pytest.mark.parametrize("points", ["per_element", "shared"])
def test_values_match_isolated_elements(request, built: Built, points: str):
    ones = (1,) * len(built.shape)
    x_shape = (5, *built.shape) if points == "per_element" else (5, *ones)
    out = (5, *built.shape)
    _expect_engine_limits(request, built, out)
    rng = np.random.default_rng(2)
    for method in _methods(built):
        x = np.broadcast_to(make_input(method, x_shape, rng), out)
        res = getattr(built.dist, method)(x)
        for idx in np.ndindex(built.shape):
            column = (slice(None), *idx)
            expected = getattr(built.element(idx), method)(x[column])
            np.testing.assert_allclose(
                res[column], expected, rtol=1e-12, atol=1e-14, err_msg=method
            )


# 4. Values never change the reading (I2)


def test_size_coincidence_is_one_point_per_element():
    dist = Normal([0.0, 1.0, 2.0], 1.0)
    x = np.array([0.5, -1.0, 3.0])
    res = dist.pdf(x)
    assert res.shape == (3,)
    for j in range(3):
        np.testing.assert_allclose(res[j], Normal(float(j), 1.0).pdf(x[j]))
    with pytest.raises(ValueError):
        dist.pdf(np.zeros(5))


# 5. Errors (I5)


def test_incompatible_shapes_raise(built: Built):
    if built.shape == ():
        pytest.skip("any x broadcasts with a distribution of shape ()")
    x = np.zeros(7)
    for method in _methods(built):
        with pytest.raises(BroadcastError) as info:
            getattr(built.dist, method)(x)
        assert str((7,)) in str(info.value)
        assert str(built.shape) in str(info.value)


# 6. Scalars (I4)


def test_scalar_output():
    assert isinstance(Normal(0, 1).pdf(0.0), np.float64)
    assert isinstance(Normal(0, 1).cf(0.5), np.complex128)
    res = Normal([0, 1], 1).pdf(0.0)
    assert isinstance(res, np.ndarray)
    assert res.shape == (2,)


def test_scalar_output_all_classes(built: Built):
    if built.shape != ():
        pytest.skip("scalar output only for a distribution of shape ()")
    for method in _methods(built):
        x = 0.5
        assert np.isscalar(getattr(built.dist, method)(x)), method


# 7. dtype (I3)


def test_dtypes(built: Built):
    for method in _methods(built):
        x = np.zeros(built.shape, dtype=np.int64)
        res = np.asarray(getattr(built.dist, method)(x))
        expected = np.complex128 if method == "cf" else np.float64
        assert res.dtype == expected, method


# 8. Bounds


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
    means = np.array([0.0, 1.0, 2.0])
    lower = np.array([[-1.0, -2.0, -3.0], [0.0, 0.5, 1.0]])
    dist = TruncatedDistribution(Normal(means, 1.0), Bounds(lower, 4.0))
    assert dist.shape == (2, 3)
    x = np.linspace(0.2, 1.5, 6)[:, None, None]
    res = dist.cdf(x)
    assert res.shape == (6, 2, 3)
    for i in range(2):
        for j in range(3):
            element = TruncatedDistribution(
                Normal(means[j], 1.0), Bounds(lower[i, j], 4.0)
            )
            np.testing.assert_allclose(res[:, i, j], element.cdf(x[:, 0, 0]))


@pytest.mark.parametrize("cls", [TruncatedDistribution, CensoredDistribution])
def test_incompatible_bounds_raise(cls):
    with pytest.raises(BroadcastError, match=r"\(2,\).*\(3,\)"):
        cls(Normal([0, 1, 2], 1), Bounds([-1, -2], 5))


def test_incompatible_lower_and_upper_raise():
    with pytest.raises(BroadcastError):
        Bounds([-1, -2], [1, 2, 3])


@pytest.mark.parametrize("cls", [TruncatedDistribution, CensoredDistribution])
def test_enlarged_samples_are_independent(cls):
    np.random.seed(0)
    dist = cls(Normal(0, 1), Bounds([-1.0, -1.0], [1.0, 1.0]))
    samples = dist.sample(20_000)
    assert samples.shape == (20_000, 2)
    assert abs(np.corrcoef(samples[:, 0], samples[:, 1])[0, 1]) < 0.05


def test_censored_enlarged_kde_cannot_sample():
    kde = KDEDistribution(np.random.default_rng(0).normal(size=50), 0.5)
    with pytest.raises(NotImplementedError, match="enlarge"):
        CensoredDistribution(kde, Bounds([-1.0, -2.0], 1.0)).sample(10)
    # Same shape: clipped baseline samples, no ICDF needed
    assert CensoredDistribution(kde, Bounds(-1.0, 1.0)).sample(10).shape == (10,)


# 9. Parameters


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
    np.testing.assert_array_equal(params.get("mean"), [0.0, 1.0])


# 10. Sampling (I7)


def test_sample_shape(request, built: Built):
    _expect_engine_limits(request, built, (7, *built.shape))
    np.random.seed(3)
    assert built.dist.sample(7).shape == (7, *built.shape)


# 11. x is never modified


def test_read_only_input(request, built: Built):
    out = (5, *built.shape)
    _expect_engine_limits(request, built, out)
    rng = np.random.default_rng(4)
    for method in _methods(built):
        x = make_input(method, out, rng)
        x.flags.writeable = False
        before = x.copy()
        getattr(built.dist, method)(x)
        np.testing.assert_array_equal(x, before)


# 12. Edge cases


def test_empty_input(request, built: Built):
    out = (0, *built.shape)
    _expect_engine_limits(request, built, out, empty=True)
    for method in _methods(built):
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
