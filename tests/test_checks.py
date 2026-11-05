import pytest

from stats_toolbox.numpy_engine.checks import BroadcastError, broadcast_with_shape


@pytest.mark.parametrize(
    "shape_x, shape_dist, expected",
    [
        ((), (), ()),
        ((), (3,), (3,)),
        ((5, 1), (3,), (5, 3)),
        ((2, 5, 1, 1), (3, 4), (2, 5, 3, 4)),
        ((0, 3), (3,), (0, 3)),
    ],
)
def test_broadcast_with_shape(shape_x, shape_dist, expected):
    """broadcast_with_shape returns the numpy broadcast shape of compatible shapes."""
    assert broadcast_with_shape(shape_x, shape_dist) == expected


def test_broadcast_error_names_both_shapes():
    """Incompatible shapes raise a BroadcastError, subclass of ValueError, naming both shapes."""
    with pytest.raises(BroadcastError) as info:
        broadcast_with_shape((5,), (3,))
    assert (
        str(info.value)
        == "Cannot broadcast x of shape (5,) with distribution of shape (3,)"
    )
    assert isinstance(info.value, ValueError)


def test_broadcast_error_custom_labels():
    """The labels of the error message can be customized."""
    with pytest.raises(
        BroadcastError, match="bounds of shape \\(2,\\) with baseline of shape \\(3,\\)"
    ):
        broadcast_with_shape((2,), (3,), x_label="bounds", dist_label="baseline")
