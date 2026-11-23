# Piecewise linear interpolation

`LinearApproxDistribution` (see the [README](../README.md)) and the sums of [convolution.md](convolution.md) evaluate their methods by piecewise linear interpolation on grids. This note describes how grids are read, what the interpolation returns on and outside them, and how shapes broadcast.

Two levels:

- `LinearApproxDistribution.set_method` is the public entry point. Use it by default.
- `LinearInterpolator`, in `stats_toolbox._numpy_engine.linear_interpolation`, is the internal engine behind it. It is not part of the public API, but the rules below are the ones of `set_method`.

## 1. Quick start

```python
import numpy as np

from stats_toolbox.distribution import LinearApproxDistribution

x = np.linspace(-4.0, 4.0, 81)
dist = LinearApproxDistribution(shape=())
dist.set_method("pdf", x, np.exp(-(x**2) / 2) / np.sqrt(2 * np.pi))

dist.pdf(0.55)  # linear interpolation between the grid points 0.5 and 0.6
dist.pdf(10.0)  # 0.0: the pdf is 0 outside its grid
```

On a segment `[x_k, x_{k+1}]`, the value is `y_k + (y_{k+1} - y_k) (x - x_k) / (x_{k+1} - x_k)`.

## 2. Arguments of `set_method`

| Argument | Meaning |
|---|---|
| `method` | `"pdf"`, `"cdf"`, `"icdf"` or `"cf"` |
| `x_grid` | Arguments of the method, along axis 0. Shape `(n_grid,)` shared by all elements, or `(n_grid, *shape)` |
| `y_grid` | Values on `x_grid`. Shape `(n_grid, *shape)` |
| `left_continuous` | `False` (default): `x_grid` strictly increasing. `True`: `x_grid` non decreasing, with repeated values allowed (section 4) |

Errors raised when the distribution is set:

- `ShapeError`: `y_grid` does not end with `shape`, or `x_grid` does not match `y_grid`, or fewer than 2 grid points.
- `GridError`: NaN in a grid, `x_grid` not sorted (or not strictly with `left_continuous=False`), or `x_grid` constant.

## 3. Behavior outside the grid

| Method | Outside `[x_0, x_{n-1}]` |
|---|---|
| `pdf`, `cf` | 0 |
| `cdf` | Linear extrapolation of the extreme segment, clipped to `[0, 1]` |
| `icdf` | Linear extrapolation of the extreme segment |

The engine offers the three behaviors through `outside`: `"extrapolate"` (extend the extreme segments), `"fill"` (return `fill_value`, NaN by default) and `"clip"` (return the extreme values). A NaN in the points gives a NaN at the same position, whatever `outside`.

## 4. Repeated values: `left_continuous=True`

The icdf of a cdf with plateaus is the main use. If the cdf is flat on `[1, 2]` at level 0.5, the icdf takes the value 1 at `p = 0.5`, then jumps to 2 right above. Its grid has the repeated `p = 0.5`:

```python
p_grid = np.array(
    [0.0, 0.5, 0.5, 1.0]
)  # cdf grid: x = 0, 1, 2, 3 and F = 0, 0.5, 0.5, 1
x_values = np.array([0.0, 1.0, 2.0, 3.0])

dist = LinearApproxDistribution(shape=())
dist.set_method("icdf", p_grid, x_values, left_continuous=True)

dist.icdf(0.25)  # 0.5
dist.icdf(0.5)  # 1.0: the first value of the repeated point
dist.icdf(0.5 + 1e-9)  # 2.0: the jump is passed, the second segment starts at 2
dist.icdf(0.75)  # 2.5
```

This gives `Q(p) = inf{x : F(x) >= p}`, with `Q(0)` the start and `Q(1)` the end of the effective support.

Rules, for a repeated value `x_i = ... = x_j`:

- **Interior repetition**: the interpolation is `y_i` at `x_i` (continuity on the left), and leaves from `y_j` right above.
- **Left edge**: if the minimum `x_0` is repeated up to `x_j`, the value at `x_0` is `y_j`, and extrapolation to the left uses the first segment of non-zero width.
- **Right edge**: the value at the repeated maximum is the one of the first occurrence, and extrapolation to the right uses the last segment of non-zero width, so it stays finite.
- Segments of width 0 have a slope 0 and are never used to interpolate or to extrapolate.

With `left_continuous=False`, a repeated value raises `GridError`, and so does a constant grid with `left_continuous=True`, which has no segment to interpolate on.

## 5. Exactness

- **Grid points of a strict grid**: the interpolation returns `y_grid` exactly, except at the last point where it can differ by rounding (about `1e-16` relative).
- **Grid points with `left_continuous=True`**: a node is reached from the segment that ends on it, so `y_i` at `x_i` is exact up to rounding. This is why tests compare values at the grid points with a tolerance.
- **Between grid points**: the result is the linear interpolation, exact for affine functions up to rounding.

```python notest
x = np.linspace(0.0, 1.0, 11)
dist = LinearApproxDistribution(shape=())
dist.set_method("pdf", x, np.sin(x))
np.testing.assert_array_equal(dist.pdf(x[:-1]), np.sin(x[:-1]))
np.testing.assert_allclose(dist.pdf(x[-1]), np.sin(x[-1]), rtol=1e-15)
```

## 6. Shapes

In `LinearApproxDistribution`, the points follow the broadcasting rule of the library, see [broadcasting.md](broadcasting.md): grids `(n_grid, *shape)` or `(n_grid,)` shared by all elements, evaluated on points that broadcast against `shape`.

```python
dist = LinearApproxDistribution(shape=(3,))
p_grid = np.linspace(0.0, 1.0, 5)  # shared by the 3 elements
x_values = np.linspace(0.0, 1.0, 5)[:, None] + np.array([0.0, 10.0, 20.0])  # (5, 3)
dist.set_method("icdf", p_grid, x_values)

dist.icdf(0.5)  # [0.5, 10.5, 20.5]: one point on every element
```

In the engine, axis 0 is the axis of the grid points, and the following axes are batch axes. The axis of the points is never guessed from a coincidence of shapes:

| Grids | Points `x` | Result |
|---|---|---|
| `x_grid`, `y_grid` of shape `(n_grid,)` | Any shape, scalars included | Shape of `x` |
| `x_grid` `(n_grid,)` shared, `y_grid` `(n_grid, m1, ..., mN)` | `(n_values, m1, ..., mN)` | Shape of `x` |
| `x_grid`, `y_grid` of shape `(n_grid, m1, ..., mN)` | `(n_values, m1, ..., mN)` | Shape of `x` |

For a single point per element, write `x[None]`. A grid axis of size 1 is shared by the points: `(n_grid, 2, 1)` grids interpolate `(n_values, 2, 3)` points. Points of any other shape raise `ShapeError`, even with a shared `x_grid`: the `y_grid` sets the shape of the points.

## 7. Good practices

- Build `x_grid` with `left_continuous=True` only when repeated values are expected: the strict check catches duplicates that come from a mistake.
- Do not extrapolate a pdf or a cf: they are 0 outside their grid. Make the grid cover the support.
- A cdf is clipped to `[0, 1]` after extrapolation, an icdf is not: restrict `p` to `[0, 1]`.
