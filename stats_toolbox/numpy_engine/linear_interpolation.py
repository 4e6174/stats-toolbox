import numpy as np
from numpy.typing import NDArray

from stats_toolbox.numpy_engine.checks import (
    check_no_nan,
    check_shapes,
    check_sorted_ascending,
    check_sufficient_size,
)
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
    make_checks: bool = False,
) -> NDArray[np.float64]:

    if make_checks:
        check_shapes(x_grid, y_grid, mode="strict")

        check_sufficient_size(x_grid, axis=0, min_size=2)

        check_no_nan(x)
        check_no_nan(x_grid)
        check_no_nan(y_grid)

        check_sorted_ascending(x_grid, strict=True)

        check_shapes(x, x_grid, mode="secondary_dims")
        check_shapes(x, y_grid, mode="secondary_dims")

    # Search the corresponding index of the x values in the grid
    index_search_results: IndexSearchResults = multi_dim_index_search(x, x_grid)

    # Get the lower and upper values in the x grid surrounding each requested value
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
        y = np.clip(y, y_grid.min(axis=0), y_grid.max(axis=0))

    if clip_to_custom is not None:
        y = np.clip(y, clip_to_custom[0], clip_to_custom[1])

    return y
