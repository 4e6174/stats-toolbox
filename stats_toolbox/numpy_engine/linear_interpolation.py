import numpy as np
from numpy.typing import NDArray

from stats_toolbox.numpy_engine.utils import (
    IndexSearchResults,
    multi_dim_index_search,
    multi_dim_value_search,
)


def linear_interpolation(
    x: NDArray[np.float64],
    x_grid: NDArray[np.float64],
    y_grid: NDArray[np.float64],
    clip_to_bounds: bool = False,
    fill_outside: float | None = None,
    clip_to_custom: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None,
) -> NDArray[np.float64]:

    if x_grid.shape != y_grid.shape:
        raise ValueError(
            f"Expected arrays of same shapes but got {x_grid.shape} and {y_grid.shape}"
        )

    # Search the corresponding index of the x values in the grid
    index_search_results: IndexSearchResults = multi_dim_index_search(x, x_grid)

    # Get the lower and upper values in the x grid surrouding each requested value
    x_inf = multi_dim_value_search(index_search_results.indexes, x_grid)
    x_sup = multi_dim_value_search(index_search_results.indexes + 1, x_grid)

    # Get the corresponding lower and upper values in the y grid
    y_inf = multi_dim_value_search(index_search_results.indexes, y_grid)
    y_sup = multi_dim_value_search(index_search_results.indexes + 1, y_grid)

    # Compute coefficient of the interpolation
    alpha = (x - x_inf) / (x_sup - x_inf)
    # Apply the coefficient to get the y values interpolated
    y = y_inf + alpha * (y_sup - y_inf)

    if fill_outside is not None:
        y[index_search_results.outside_values] = fill_outside

    if clip_to_bounds:
        y = np.clip(y, y_grid[0], y_grid[-1])

    if clip_to_custom is not None:
        y = np.clip(y, clip_to_custom[0], clip_to_custom[1])

    return y
