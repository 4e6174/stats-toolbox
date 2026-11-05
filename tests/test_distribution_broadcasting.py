"""Broadcasting rule of the distributions.

The public methods broadcast their argument with the distribution shape following numpy rules, see
docs/broadcasting.md. These tests check the output shapes and types, the alignment of the points of x with the
elements of the distribution, and the shape errors. The accuracy of the computed values is checked in
test_distribution_values.py.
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

# Output shape


@pytest.mark.parametrize("x_kind", X_KINDS)
def test_shape_matrix(built: Built, x_kind: str):
    """Every method returns np.broadcast_shapes(x.shape, dist.shape), for every kind of x."""
    rng = np.random.default_rng(1)
    x_shape = x_shape_of(x_kind, built.shape)
    out = np.broadcast_shapes(x_shape, built.shape)
    for method in built.case.methods:
        x = make_input(method, x_shape, rng)
        res = getattr(built.dist, method)(x)
        assert np.shape(res) == out, (method, x_shape)


# Alignment of the points of x with the elements of the distribution


@pytest.mark.parametrize("points", ["per_element", "shared"])
def test_elements_match_isolated_distributions(built: Built, points: str):
    """res[i, j] equals element j, built on its own, evaluated at x[i, j], with per-element or shared points."""
    ones = (1,) * len(built.shape)
    x_shape = (5, *built.shape) if points == "per_element" else (5, *ones)
    out = (5, *built.shape)
    rng = np.random.default_rng(2)
    for method in built.case.methods:
        x = np.broadcast_to(make_input(method, x_shape, rng), out)
        res = getattr(built.dist, method)(x)
        for idx in np.ndindex(built.shape):
            column = (slice(None), *idx)
            expected = getattr(built.element(idx), method)(x[column])
            np.testing.assert_allclose(
                res[column], expected, rtol=1e-12, atol=1e-14, err_msg=method
            )


def test_size_coincidence_is_one_point_per_element():
    """An x of shape dist.shape is read as one point per element, an x of another size raises."""
    dist = Normal([0.0, 1.0, 2.0], 1.0)
    x = np.array([0.5, -1.0, 3.0])
    res = dist.pdf(x)
    assert res.shape == (3,)
    for j in range(3):
        np.testing.assert_allclose(res[j], Normal(float(j), 1.0).pdf(x[j]))
    with pytest.raises(BroadcastError):
        dist.pdf(np.zeros(5))


# Incompatible shapes


def test_incompatible_shapes_raise(built: Built):
    """Every method raises a BroadcastError naming both shapes when x does not broadcast."""
    if built.shape == ():
        pytest.skip("any x broadcasts with a distribution of shape ()")
    x = np.zeros(7)
    for method in built.case.methods:
        with pytest.raises(BroadcastError) as info:
            getattr(built.dist, method)(x)
        assert str((7,)) in str(info.value)
        assert str(built.shape) in str(info.value)


# Output types


def test_scalar_output():
    """A scalar x gives a numpy scalar on a distribution of shape (), and an array otherwise."""
    assert isinstance(Normal(0, 1).pdf(0.0), np.float64)
    assert isinstance(Normal(0, 1).cf(0.5), np.complex128)
    res = Normal([0, 1], 1).pdf(0.0)
    assert isinstance(res, np.ndarray)
    assert res.shape == (2,)


def test_scalar_output_all_classes(built: Built):
    """Every class returns a scalar for a scalar x on a distribution of shape ()."""
    if built.shape != ():
        pytest.skip("scalar output only for a distribution of shape ()")
    for method in built.case.methods:
        assert np.isscalar(getattr(built.dist, method)(0.5)), method


def test_dtypes(built: Built):
    """An integer x gives a float64 output, and a complex128 output for cf."""
    for method in built.case.methods:
        x = np.zeros(built.shape, dtype=np.int64)
        res = np.asarray(getattr(built.dist, method)(x))
        expected = np.complex128 if method == "cf" else np.float64
        assert res.dtype == expected, method


# Bounds of truncated and censored distributions


def test_truncated_linear_approx_with_bounds_of_shape_1():
    """Bounds of shape (1,) on a LinearApprox of shape () give a distribution of shape (1,)."""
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
    """Bounds of shape (3,) on a baseline of shape () give a distribution of shape (3,)."""
    dist = cls(Normal(0, 1), Bounds([-1, -2, -3], 5))
    assert dist.shape == (3,)
    assert dist.cdf(0.0).shape == (3,)


def test_bounds_enlarge_batched_baseline():
    """Bounds (2, 3) on a baseline (3,) give a shape (2, 3), element [i, j] using baseline j and bounds [i, j]."""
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
def test_enlarged_samples_are_independent(cls):
    """The copies of an enlarged scalar baseline are sampled independently of each other."""
    np.random.seed(0)
    dist = cls(Normal(0, 1), Bounds([-1.0, -1.0], [1.0, 1.0]))
    samples = dist.sample(20_000)
    assert abs(np.corrcoef(samples[:, 0], samples[:, 1])[0, 1]) < 0.05


@pytest.mark.parametrize("cls", [TruncatedDistribution, CensoredDistribution])
def test_incompatible_bounds_raise(cls):
    """Bounds that do not broadcast with the baseline raise a BroadcastError naming both shapes."""
    with pytest.raises(BroadcastError, match=r"\(2,\).*\(3,\)"):
        cls(Normal([0, 1, 2], 1), Bounds([-1, -2], 5))


def test_incompatible_lower_and_upper_raise():
    """Lower and upper bounds that do not broadcast together raise a BroadcastError."""
    with pytest.raises(BroadcastError):
        Bounds([-1, -2], [1, 2, 3])


def test_censored_enlarged_kde_cannot_sample():
    """Sampling a censored KDE enlarged by its bounds raises, sampling it without enlargement works."""
    kde = KDEDistribution(np.random.default_rng(0).normal(size=50), 0.5)
    with pytest.raises(NotImplementedError, match="enlarge"):
        CensoredDistribution(kde, Bounds([-1.0, -2.0], 1.0)).sample(10)
    # Same shape: clipped baseline samples, no ICDF needed
    assert CensoredDistribution(kde, Bounds(-1.0, 1.0)).sample(10).shape == (10,)


# Parameters, mean and var


def test_parameters_accept_lists_and_ints():
    """Lists and integers are accepted as parameters, converted to float64 and broadcast."""
    dist = Normal([0, 1, 2], 1)
    assert dist.shape == (3,)
    assert dist.params.get("mean").dtype == np.float64
    assert dist.pdf(0.5).shape == (3,)
    assert Exponential([1, 2]).cf(0.5).shape == (2,)


def test_parameters_set_keeps_shape():
    """Parameters.set accepts a new value of the same shape, and refuses a change of shape."""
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


def test_mean_and_var_have_distribution_shape(built: Built):
    """mean and var have the distribution shape and dtype float64, and are scalars for a shape ()."""
    for name in ("mean", "var"):
        try:
            value = getattr(built.dist, name)
        except NotImplementedError:
            continue
        assert np.shape(value) == built.shape, name
        assert np.asarray(value).dtype == np.float64, name
        if built.shape == ():
            assert np.isscalar(value), name


def test_parametric_mean_and_var_are_broadcast():
    """mean and var of parametric distributions are broadcast to the distribution shape, read-only."""
    normal = Normal(0.5, [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(normal.mean, [0.5, 0.5, 0.5])
    np.testing.assert_array_equal(normal.var, [1.0, 4.0, 9.0])
    exponential = Exponential(np.ones((3, 1)) * [1.0, 2.0])
    np.testing.assert_array_equal(exponential.mean, [[1.0, 2.0]] * 3)
    np.testing.assert_array_equal(exponential.var, [[1.0, 4.0]] * 3)
    for value in (normal.mean, normal.var, exponential.mean, exponential.var):
        assert not value.flags.writeable


def test_linear_approx_properties_are_broadcast():
    """set_property accepts values broadcastable to the shape, and mean and var are broadcast to it."""
    dist = LinearApproxDistribution((3, 4))
    dist.set_property("mean", 1)
    dist.set_property("var", [1, 2, 3, 4])
    np.testing.assert_array_equal(dist.mean, np.ones((3, 4)))
    np.testing.assert_array_equal(dist.var, np.tile([1.0, 2.0, 3.0, 4.0], (3, 1)))
    with pytest.raises(NumpyEngineError):
        dist.set_property("mean", [1.0, 2.0])
    scalar = LinearApproxDistribution(())
    scalar.set_property("mean", 2)
    assert np.isscalar(scalar.mean)


def test_linear_approx_set_method_accepts_lists():
    """set_method converts list grids, to complex128 for cf, and refuses an unknown method."""
    dist = LinearApproxDistribution((2,))
    dist.set_method("cdf", [0, 1, 2], [[0, 0], [0.5, 0.2], [1, 1]])
    dist.set_method("cf", [-1, 0, 1], [[0.5, 0.5], [1, 1], [0.5, 0.5]])
    assert dist.cdf(0.5).shape == (2,)
    assert dist.cf(0.5).dtype == np.complex128
    with pytest.raises(ValueError, match="Unknown method"):
        dist.set_method("sf", [0, 1], [[0, 0], [1, 1]])


# Sampling


def test_sample_shape(built: Built):
    """sample(n) returns an array of shape (n, *dist.shape)."""
    np.random.seed(3)
    assert built.dist.sample(7).shape == (7, *built.shape)


# Handling of x


def test_read_only_input(built: Built):
    """Every method accepts a read-only x and leaves it unchanged."""
    out = (5, *built.shape)
    rng = np.random.default_rng(4)
    for method in built.case.methods:
        x = make_input(method, out, rng)
        x.flags.writeable = False
        before = x.copy()
        getattr(built.dist, method)(x)
        np.testing.assert_array_equal(x, before)


def test_empty_input(built: Built):
    """An empty x gives an empty output of the broadcast shape, without error."""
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
    """An implementation returning a smaller shape or a read-only view still gives a writable output of the broadcast shape."""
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
