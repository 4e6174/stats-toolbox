"""
Interface of the distributions: output types, parameters and setters, mean and var, sampling, handling of the input.
"""

import numpy as np
import pytest
from conftest import Built, make_input

from stats_toolbox.distribution import (
    Exponential,
    KDEDistribution,
    LinearApproxDistribution,
    LogLogistic,
    LogNormal,
    Normal,
    lighten,
    relax,
)
from stats_toolbox.distribution.core import support
from stats_toolbox.distribution.parametric.core import (
    Parameters,
    ParametricDistribution,
)
from stats_toolbox.distribution.special import PlaceholderDistribution
from stats_toolbox.errors import (
    GridError,
    InvalidArgumentError,
    NotFittedError,
    ShapeError,
    UnsupportedOperationError,
)
from stats_toolbox.transforms import (
    Bounds,
    MixtureDistribution,
    TruncatedDistribution,
)

# Names


def test_name_default_and_rename():
    """A distribution has a default name, rename changes it and returns the distribution."""
    dist = Normal(0, 1)
    assert dist.name == "Normal"
    assert dist.rename("X") is dist
    assert dist.name == "X"
    assert repr(dist) == "X with shape ()"


def test_name_composition():
    """The name of a transform is built from the name of its baseline, renamed or not."""
    base = Normal([0.0, 1.0], 1.0)
    assert TruncatedDistribution(base, Bounds(lower=0.0)).name == "Truncated Normal"
    base.rename("X")
    assert TruncatedDistribution(base, Bounds(lower=0.0)).name == "Truncated X"
    mix = MixtureDistribution([base, Exponential(1.0)], [0.5, 0.5])
    assert mix.name == "Mixture of X, Exponential"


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


# Parameters, mean and var


def test_parameters_accept_lists_and_ints():
    """Lists and integers are accepted as parameters, converted to float64 and broadcast."""
    dist = Normal([0, 1, 2], 1)
    assert dist.shape == (3,)
    assert dist.params.get("mean").dtype == np.float64
    assert dist.pdf(0.5).shape == (3,)
    assert Exponential([1, 2]).cf(0.5).shape == (2,)


def test_lognormal_fit_leaves_the_distribution_unchanged_on_failure():
    """fit raises InvalidArgumentError for samples that are not strictly positive, not finite or all equal, and
    ShapeError for fewer than 2 samples, and an unfitted distribution stays unfitted."""
    dist = LogNormal()
    for samples, error in (
        ([1.0, 0.0, 2.0], InvalidArgumentError),
        ([1.0, -1.0, 2.0], InvalidArgumentError),
        ([1.0, np.inf, 2.0], InvalidArgumentError),
        ([2.0, 2.0, 2.0], InvalidArgumentError),
        ([2.0], ShapeError),
    ):
        with pytest.raises(error):
            dist.fit(samples)
        assert not dist.is_fitted
    with pytest.raises(InvalidArgumentError):
        LogNormal(mu=0.0)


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


def test_support_open_bounds_are_never_given_to_the_methods():
    """With open bounds, _pdf and _cdf only receive points inside the support, and the bounds themselves get a pdf
    of 0 and a cdf of 0 or 1, whereas closed bounds receive them."""
    received = []

    def toy(**bounds):
        # support modifies the class in place: one class per case
        class Toy(ParametricDistribution):
            _params = Parameters({"a": 0.0})
            _mean = _var = 0.0

            def _pdf(self, x):
                received.append(x)
                return np.ones_like(x)

            def _cdf(self, x):
                received.append(x)
                return 0.5 * np.ones_like(x)

            _icdf = _cf = _pdf

        return support(lower=0.0, upper=1.0, **bounds)(Toy)()

    x = np.array([-1.0, 0.0, 0.5, 1.0, 2.0])
    closed = toy()
    np.testing.assert_array_equal(closed.pdf(x), [0, 1, 1, 1, 0])
    np.testing.assert_array_equal(closed.cdf(x), [0, 0.5, 0.5, 1, 1])
    assert 0.0 in received[0] and 1.0 in received[0]

    received.clear()
    opened = toy(open_lower=True, open_upper=True)
    np.testing.assert_array_equal(opened.pdf(x), [0, 0, 1, 0, 0])
    np.testing.assert_array_equal(opened.cdf(x), [0, 0, 0.5, 1, 1])
    for points in received:
        assert (points > 0.0).all() and (points < 1.0).all()


def test_loglogistic_moments_are_infinite_for_a_small_shape():
    """The mean of a LogLogistic is infinite for beta <= 1 and its var for beta <= 2, element by element, and finite
    above."""
    dist = LogLogistic(1.0, [0.5, 1.0, 1.5, 2.0, 2.5])
    assert (np.isinf(dist.mean) == [True, True, False, False, False]).all()
    assert (np.isinf(dist.var) == [True, True, True, True, False]).all()


def test_parameters_refuse_values_outside_their_domain():
    """Parameters raises InvalidArgumentError for a non finite value, or a non strictly positive value of a
    parameter declared positive."""
    cases = [
        ({"mean": np.nan}, []),
        ({"mean": [0.0, np.inf]}, []),
        ({"std": 0.0}, ["std"]),
        ({"std": [[1.0, 2.0], [-1.0, 3.0]]}, ["std"]),
        ({"std": np.inf}, ["std"]),
    ]
    for params, positive in cases:
        with pytest.raises(InvalidArgumentError):
            Parameters(params, positive=positive)


def test_kde_fast_estimate_refuses_invalid_arguments():
    """fast_estimate raises InvalidArgumentError for an argument out of its domain, and GridError for a grid that
    needs more points than max_points."""
    kde = KDEDistribution(np.random.default_rng(0).normal(size=100))
    for kwargs in [
        {"points_per_bandwidth": 0.0},
        {"n_kernel_std": 0.0},
        {"cf_padding": 1},
        {"max_points": 1},
    ]:
        with pytest.raises(InvalidArgumentError):
            kde.fast_estimate(**kwargs)
    with pytest.raises(GridError):
        kde.fast_estimate(max_points=64)


@pytest.mark.parametrize("approximate", [relax, lighten])
def test_grid_approximation_errors(approximate):
    """relax and lighten raise InvalidArgumentError for an argument out of its domain, UnsupportedOperationError
    when none of pdf, cdf, icdf, cf is provided, and GridError for a cdf that does not tend to 0 and 1."""
    for kwargs in [
        {"n_points": 1},
        {"tail_mass": 0.0},
        {"tail_mass": 1.0},
        {"cf_step": 0.0},
        {"min_width": 0.0},
        {"cf_padding": 0},
    ]:
        with pytest.raises(InvalidArgumentError):
            approximate(Normal(), **kwargs)
    with pytest.raises(UnsupportedOperationError):
        approximate(PlaceholderDistribution(()))
    flat = PlaceholderDistribution(())
    flat.set_method("cdf", lambda x: np.full(np.shape(x), 0.5))
    with pytest.raises(GridError):
        approximate(flat)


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
    with pytest.raises(ShapeError):
        dist.set_property("mean", [1.0, 2.0])
    scalar = LinearApproxDistribution(())
    scalar.set_property("mean", 2)
    assert np.isscalar(scalar.mean)


def test_linear_approx_set_method_accepts_lists():
    """set_method converts list grids, to complex128 for cf, forwards left_continuous to accept repeated values,
    and refuses an unknown method."""
    dist = LinearApproxDistribution((2,))
    dist.set_method("cdf", [0, 1, 2], [[0, 0], [0.5, 0.2], [1, 1]])
    dist.set_method("cf", [-1, 0, 1], [[0.5, 0.5], [1, 1], [0.5, 0.5]])
    assert dist.cdf(0.5).shape == (2,)
    assert dist.cf(0.5).dtype == np.complex128
    repeated = ([0.0, 0.5, 0.5, 1.0], [[0, 0], [1, 1], [2, 2], [3, 3]])
    with pytest.raises(GridError):
        dist.set_method("icdf", *repeated)
    dist.set_method("icdf", *repeated, left_continuous=True)
    with pytest.raises(InvalidArgumentError, match="Unknown method"):
        dist.set_method("sf", [0, 1], [[0, 0], [1, 1]])


def test_linear_approx_unset_raises_unsupported_operation():
    """A method or property used before being set raises UnsupportedOperationError, naming it."""
    dist = LinearApproxDistribution((2,))
    with pytest.raises(UnsupportedOperationError, match="^pdf is not available"):
        dist.pdf(0.0)
    with pytest.raises(UnsupportedOperationError, match="^mean is not available"):
        _ = dist.mean


# Sampling


def test_sample_shape(built: Built):
    """sample(n) returns an array of shape (n, *dist.shape)."""
    assert built.dist.sample(7, rng=3).shape == (7, *built.shape)


def test_sample_broadcast_shape(built: Built):
    """sample_broadcast(n, shape) returns an array of shape (n, *shape) for a shape enlarging dist.shape."""
    shape = (2, *built.shape)
    assert built.dist.sample_broadcast(7, shape, rng=3).shape == (7, *shape)


def test_sample_broadcast_refuses_smaller_shape(built: Built):
    """sample_broadcast raises when dist.shape does not broadcast to the requested shape."""
    if built.shape == ():
        pytest.skip("a distribution of shape () broadcasts to any shape")
    with pytest.raises(ShapeError):
        built.dist.sample_broadcast(7, built.shape[1:])


def test_sample_is_reproducible(built: Built):
    """A seed gives the same samples, and a Generator is advanced by each draw."""
    np.testing.assert_array_equal(
        built.dist.sample(7, rng=0), built.dist.sample(7, rng=0)
    )
    shape = (2, *built.shape)
    np.testing.assert_array_equal(
        built.dist.sample_broadcast(7, shape, rng=0),
        built.dist.sample_broadcast(7, shape, rng=0),
    )
    if not built.case.random:
        return
    rng = np.random.default_rng(0)
    assert not np.array_equal(
        built.dist.sample(7, rng=rng), built.dist.sample(7, rng=rng)
    )


def test_sample_leaves_global_state_unchanged(built: Built):
    """Sampling does not draw from the global numpy generator, with or without rng."""
    state = np.random.get_state()
    built.dist.sample(7, rng=0)
    built.dist.sample(7)
    after = np.random.get_state()
    assert (
        state[0] == after[0]
        and np.array_equal(state[1], after[1])
        and state[2:] == after[2:]
    )


def test_sample_without_icdf_raises():
    """Sampling a distribution without icdf raises UnsupportedOperationError, naming sample."""
    dist = PlaceholderDistribution(())
    dist.set_method("cdf", Normal(0, 1).cdf)
    with pytest.raises(UnsupportedOperationError, match="^sample is not available"):
        dist.sample(7, rng=0)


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


def test_evaluate_safety_net():
    """An implementation returning a smaller shape or a read-only view still gives a writable output of the broadcast shape."""
    dist = PlaceholderDistribution((3,))
    dist.set_method("pdf", lambda x: np.float64(1.0))
    dist.set_method("cdf", lambda x: np.full(3, 0.5))
    dist.set_method("icdf", lambda x: x)  # read-only view of the input
    res = dist.pdf(np.zeros((5, 1)))
    assert res.shape == (5, 3)
    assert res.flags.writeable
    res = dist.cdf(np.zeros((5, 1)))
    assert res.shape == (5, 3)
    assert res.flags.writeable
    res = dist.icdf(0.5)
    assert res.shape == (3,)
    assert res.flags.writeable
