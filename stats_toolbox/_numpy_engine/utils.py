"""Array utilities shared by the numpy engine."""

from numpy.typing import NDArray


def append_unit_axes(a: NDArray, n: int) -> NDArray:
    """View of a with n unit axes added on the right, to broadcast it against arrays with n more trailing axes."""
    return a.reshape(a.shape + (1,) * n)
