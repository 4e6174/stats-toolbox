import numpy as np
from numpy.typing import NDArray
from scipy.stats import rankdata

from stats_toolbox.errors import ShapeError


def pseudo_observations(samples: NDArray) -> NDArray[np.float64]:
    """Rank-transform samples to the unit interval, to estimate a copula without knowing the marginals.

    Args:
        samples (NDArray): Observations. Shape (dim, n, *shape).

    Returns:
        NDArray[np.float64]: rank / (n + 1) along the axis of the observations, in (0, 1). Ties get the mean of their
            ranks. Shape (dim, n, *shape).

    Raises:
        ShapeError: If samples has fewer than 2 axes.
    """
    samples = np.asarray(samples)
    if samples.ndim < 2:
        raise ShapeError(f"samples must have shape (dim, n, ...), got {samples.shape}")
    n = samples.shape[1]
    return np.asarray(rankdata(samples, axis=1) / (n + 1), dtype=np.float64)
