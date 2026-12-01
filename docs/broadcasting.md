# Working with distribution shapes: a user guide

This guide explains how to work with batches of distributions in `stats_toolbox`: which shapes to pass to the methods, which shapes you get back, and the habits that keep your code correct and fast.

If you only remember one thing: **distributions broadcast against your input exactly like numpy arrays do**.

## 1. Mental model

A distribution has a **shape**, available as `dist.shape`. Every element of that shape is an independent distribution.

```python
import numpy as np

from stats_toolbox.distribution import Normal

Normal(mean=0.0, std=1.0).shape  # ()      one distribution
Normal(mean=[0.0, 1.0, 2.0], std=1.0).shape  # (3,)    three distributions
```

Think of `dist` as an array of distributions. Its shape plays the role of an array shape, and its methods (`pdf`, `cdf`, `icdf`, `cf`) behave like numpy functions applied element-wise to that array.

## 2. The rule

> `pdf`, `cdf`, `icdf` and `cf` broadcast their argument with `dist.shape` following numpy rules (axes aligned on the right).
> The output shape is `np.broadcast_shapes(x.shape, dist.shape)`.

This is the same convention as `scipy.stats`. It has no special cases:

- The output shape depends only on shapes, never on values.
- The output always contains at least `dist.shape`, even when `x` is a scalar.
- Axes of `x` on the left of `dist.shape` are kept in front of the output.
- Axes of `x` facing an axis of `dist.shape` must have the same size, or size 1.
- Incompatible shapes raise a `BroadcastError` (from `stats_toolbox.errors`, a subclass of `ShapeError` and `ValueError`) that names both shapes.
- The result is an `ndarray`, except for a scalar `x` on a distribution of shape `()`, which gives a numpy scalar.

## 3. Cheat sheet

For a distribution of shape `(3,)`:

```python
dist = Normal(mean=[0.0, 1.0, 2.0], std=1.0)
```

| `x.shape` | Output | Reading |
|---|---|---|
| `()` (scalar) | `(3,)` | same point on every distribution |
| `(1,)` | `(3,)` | same point on every distribution |
| `(3,)` | `(3,)` | **one point per distribution** |
| `(5, 1)` | `(5, 3)` | 5 points shared by all distributions; `r[i, j]` is the density of distribution `j` at `x[i, 0]` |
| `(5, 3)` | `(5, 3)` | 5 points for each distribution; `r[i, j]` is the density of distribution `j` at `x[i, j]` |
| `(2, 5, 1)` | `(2, 5, 3)` | extra leading axes are kept |
| `(5,)` | error | 5 does not match 3 |

For a distribution of shape `()`, any `x` works and the output has the shape of `x`.

## 4. Recipes

### Evaluate one point on every distribution

Pass a scalar.

```python
dist.pdf(0.5)  # (3,)
```

### Evaluate n points on every distribution

Your points must live on an axis that faces no axis of the distribution. Append `len(dist.shape)` axes of size 1 on the right, by hand or with `as_grid_points`:

```python
x = np.linspace(-3, 3, 5)  # (5,)

dist.pdf(x[:, None])  # (5, 3)     dist.shape == (3,)

dist2 = Normal(mean=np.zeros((3, 1)), std=np.ones((1, 4)))  # shape (3, 4)
dist2.pdf(x[:, None, None])  # (5, 3, 4)

# works for any shape
from stats_toolbox.distribution import as_grid_points

dist.pdf(as_grid_points(x, dist))  # (5, 3)
dist2.pdf(as_grid_points(x, dist2))  # (5, 3, 4)
```

`as_grid_points` returns a view: nothing is copied.

Without the extra axis, `dist.pdf(x)` asks something else: *one point per distribution*. It works if `x.shape == dist.shape`, and fails otherwise.

### Use a different set of points for each distribution

Pass an `x` that already has the shape `(n, *dist.shape)`. Column `j` is the grid of distribution `j`, and nothing needs to be added.

### Mix several distributions with a batch of grids

Leading axes are free. With `x` of shape `(k, n, 1)` and `dist.shape == (3,)`, the output has shape `(k, n, 3)`.

### Sample, then evaluate

`dist.sample(n)` returns an array of shape `(n, *dist.shape)`. You can pass it directly to `pdf`, `cdf` or `icdf`. Pass `rng` (a seed or a `np.random.Generator`) for reproducible draws.

```python
samples = dist.sample(1000, rng=0)  # (1000, 3)
dist.cdf(samples)  # (1000, 3)
```

### Characteristic function on a frequency grid

`FourierGrid.t` has shape `(n,)` for a shared grid. Add the distribution axes the same way as for any other grid:

```python
from stats_toolbox.convolution import FourierGrid

grid = FourierGrid(x0=-10.0, dx=0.1, n=256)
cf_values = dist.cf(as_grid_points(grid.t, dist))  # (256, 3)
```

To sum independent distributions, use `convolve` from `stats_toolbox.convolution`: it follows the broadcasting rule, and takes care of the grid axes. See [convolution.md](convolution.md).

## 5. Building distributions

### Parametric distributions

Parameters broadcast together, and the distribution shape is the result.

```python
Normal(mean=0.0, std=1.0).shape  # ()
Normal(mean=[0.0, 1.0, 2.0], std=1.0).shape  # (3,)
Normal(mean=np.zeros((3, 1)), std=np.ones((1, 4))).shape  # (3, 4)
```

Parameters can be scalars, lists or arrays, and are converted to `float64`. They are checked at construction: a non finite value, or a non positive value where the parameter must be positive (`std`, shape parameters...), raises an `InvalidArgumentError`. `dist.mean` and `dist.var` always have the shape `dist.shape`, and are read-only.

A subclass of `Distribution` implements `_mean` and `_var`, like `_pdf` or `_cdf`, and may return any value broadcastable to `shape`: the public `mean` and `var` convert it to `float64` and broadcast it to `shape`, as a numpy scalar for the shape `()`.

Distributions are immutable: their parameters and numerical attributes cannot be changed after construction. Build a new distribution instead. The only thing that can be changed is the name, see below. `LinearApproxDistribution` is the exception, and is filled through its `set_*` methods.

### Standard distributions

`Uniform` and `Dirac` have no parameter: they always have shape `()`, and `dist.mean` and `dist.var` are scalars. To batch them, move or rescale them with an `AffineTransformationDistribution` whose `loc` and `scale` broadcast.

### Non-parametric distributions

| Class | Inputs | Distribution shape |
|---|---|---|
| `KDEDistribution` | `samples`: `(n_samples, *shape)`; `kernel_std`: broadcastable to `shape` | `samples.shape[1:]` |
| `LinearApproxDistribution` | `shape` at construction; `y_grid`: `(n_grid, *shape)`; `x_grid`: `(n_grid,)` shared, or `(n_grid, *shape)` | `shape` |

Axis 0 of the grids and the samples is the axis of points. It is not part of `dist.shape`.

### Truncated and censored distributions

Bounds broadcast with the baseline distribution, **and can enlarge it**. A scalar baseline can be conditioned by different bounds, which gives one distribution per bound:

```python
from stats_toolbox.transforms import Bounds, TruncatedDistribution

base = Normal(mean=0.0, std=1.0)  # shape ()
trunc = TruncatedDistribution(base, Bounds(lower=[-1.0, -2.0, -3.0], upper=5.0))
trunc.shape  # (3,)
```

The three elements are **independent copies** of the baseline, each truncated by its own bounds. The same rule applies to a baseline with a shape: with a baseline of shape `(3,)` and bounds of shape `(2, 3)`, you get a distribution of shape `(2, 3)`, where element `[i, j]` uses baseline `j` and bounds `[i, j]`.

### Sums of independent distributions

`convolve` from `stats_toolbox.convolution` follows the same rule: the shapes of the distributions broadcast together, and element `[i]` of the result is the sum of the elements `[i]` of the inputs. The result is a `LinearApproxDistribution` of the broadcast shape:

```python
from stats_toolbox.convolution import FourierGrid, convolve
from stats_toolbox.distribution import Exponential

grid = FourierGrid(x0=-10.0, dx=0.05, n=1024)
convolve(
    [Normal(mean=[0.0, 1.0, 2.0], std=1.0), Exponential(mean=1.0)], grid
).shape  # (3,)
```

See [convolution.md](convolution.md) for the choice of the grid.

### Names

Every distribution has a `name`, used in its `repr` and in the messages of the library. The default is the name of the class, and transforms build theirs from their baseline. `rename` sets another one and returns the distribution:

```python
from stats_toolbox.transforms import Bounds, TruncatedDistribution

dist = Normal(mean=[0.0, 1.0, 2.0], std=1.0)
dist.name  # "Normal"
TruncatedDistribution(dist, Bounds(lower=0.0)).name  # "Truncated Normal"
dist.rename("Demand")
repr(dist)  # "Demand of shape (3,)"
```

## 6. Good practices

1. **Print `dist.shape` first.** Most shape errors come from a wrong assumption about it. In a notebook, check it before the first evaluation.
2. **Write the axes you mean.** Prefer `x[:, None]` or `as_grid_points(x, dist)` over relying on a coincidence of sizes. `x[:, None]` says "points"; a bare `x` says "one value per distribution".
3. **Test with sizes that differ.** If you prototype with `n == dist.shape[0]`, a missing `[:, None]` goes unnoticed because both readings are valid. Use `n = 7` and a shape such as `(3,)` while developing.
4. **Assert output shapes.** A one-line `assert r.shape == (n, *dist.shape)` after an evaluation documents your intent and catches mistakes early.
5. **Batch instead of looping.** One distribution of shape `(1000,)` evaluated once is much faster than 1000 distributions of shape `()` in a Python loop. Elements are independent, so batching is free.
6. **Use `np.broadcast_shapes` to plan.** `np.broadcast_shapes(x.shape, dist.shape)` gives the output shape before you compute anything.
7. **Mind the memory.** The output has `prod(out)` elements. Evaluating `n` points on a distribution of shape `(1000, 1000)` produces `n * 10^6` values. For `KDEDistribution`, intermediate memory is further multiplied by `n_samples`, so split large grids into chunks.
8. **Do not squeeze.** Keep size-1 axes until the end. Squeezing and re-adding axes is the main way to misalign them.
9. **Build a new distribution to change it.** Distributions are immutable, except for their name, and `mean` and `var` are read-only: copy them before modifying.
10. **Pass floats.** Integer inputs are converted, but passing `float64` avoids surprises and extra copies.

## 7. Troubleshooting

| Symptom | Likely cause |
|---|---|
| `BroadcastError` naming the shape of `x` and the shape of the distribution | `x` of shape `(n,)` on a distribution of shape `(m,)` with `n != m`: add `x[:, None]` |
| Output of shape `(m,)` instead of `(n, m)` | `n == m`, so `x` was read as one point per distribution |
| Output with `dist.shape` for a scalar input | Expected: the output always contains `dist.shape` |
| `InvalidArgumentError` at construction | A parameter is outside its domain: non finite, or non positive where it must be positive |
| `AttributeError` when assigning an attribute | Distributions are immutable (except for their name): build a new one |
| `UnsupportedOperationError` "`<op>` is not available for `<Class>`" | The distribution does not provide this operation, for example `icdf` of a `KDEDistribution`, `cf` of a `Beta` or `pdf` of a `Dirac` |

## 8. Out of scope

`stats_toolbox.convolution.arrays` works on arrays of values sampled on a grid, with a different convention: axis 0 is the axis of grid points, and the following axes are batch axes. It does not apply this broadcasting rule. `convolve` from `stats_toolbox.convolution` does: prefer it, and see [convolution.md](convolution.md) before using the arrays directly.
