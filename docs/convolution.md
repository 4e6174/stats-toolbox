# Sums of independent variables

`stats_toolbox.convolution` computes the distribution of `X1 + X2 + ... + Xk` for independent variables, by Fourier methods on a regular grid. The density of a sum is the convolution of the densities, and its characteristic function is the product of the characteristic functions:

- `f_{X+Y} = f_X * f_Y`
- `φ_{X+Y}(t) = φ_X(t) φ_Y(t)`

The module has two levels:

- `convolve` takes distributions and returns a distribution. It follows the broadcasting rule of the library (see [broadcasting.md](broadcasting.md)). Use it by default.
- `stats_toolbox.convolution.arrays` works on arrays of values sampled on a grid, for values that do not come from a distribution, or to control each step.

## 1. Quick start

```python
import numpy as np

from stats_toolbox.convolution import FourierGrid, convolve
from stats_toolbox.distribution import Exponential, Normal

grid = FourierGrid(x0=-10.0, dx=0.02, n=2**11)  # points -10, -9.98, ..., 30.94
total = convolve([Normal(mean=2.0, std=1.0), Exponential(mean=1.5)], grid)

total.pdf(3.0)
total.cdf(5.0)  # P(X + Y <= 5)
total.mean, total.var  # (3.5, 3.25): exact sums of the moments
```

The result is a `LinearApproxDistribution`:

| Method or property | Content |
|---|---|
| `pdf` | Density of the sum on the grid, set to 0 where it is below `PDF_NOISE_FLOOR` (1e-12) times its maximum, and normalized to integrate to 1, interpolated linearly. 0 outside the grid |
| `cdf` | Integral of the pdf from the start of the grid, interpolated linearly |
| `icdf` | Inverse of the cdf. `icdf(0)` and `icdf(1)` are the bounds of the effective support, and a gap in the support gives a jump |
| `sample` | Available, from the icdf |
| `cf` | Characteristic function on the frequencies of the grid, interpolated linearly. 0 beyond `π / dx` |
| `mean`, `var` | Exact sums of the moments of the inputs, when they all provide them. Otherwise not available |

## 2. Shapes

The shapes of the distributions broadcast together: element `[i]` of the result is the distribution of the sum of the elements `[i]` of the inputs.

```python
batch = convolve([Normal(mean=[0.0, 1.0, 2.0], std=1.0), Exponential(mean=1.0)], grid)
batch.shape  # (3,): Normal(j, 1) + Exponential(1), for j = 0, 1, 2
```

To sum several distributions, pass them all at once rather than convolving the results again: each convolution adds its own approximation error.

## 3. Choosing the grid

`convolve` computes on a regular grid, and its accuracy depends on it. There are two ways to get one:

| | `auto_grid` | `FourierGrid` by hand |
|---|---|---|
| Effort | One call, nothing to know about the inputs | You compute the support and the step of the case |
| Grid | Sized from proxy criteria: quantiles, moments, characteristic functions | Sized for what you need |
| Accuracy | Enough to avoid aliasing, coarse between the grid points | As fine as you choose |
| Cost | Few points, fast | Depends on your choice |

Use `auto_grid` to explore, prototype, or when the inputs change from one run to the next. Build the grid by hand for a case you want to control: values read between the grid points, tails, a final result.

### 3.1 `auto_grid`

`auto_grid` takes the same distributions and the same `via` as `convolve`, and returns a `FourierGrid`:

```python
from stats_toolbox.convolution import auto_grid

laws = [Normal(mean=2.0, std=1.0), Exponential(mean=1.5)]
automatic = convolve(laws, auto_grid(laws))
```

It does not solve the problem exactly: it replaces the two conditions of the next section by criteria that are cheap to evaluate on any distribution.

- **Extent**: it covers the quantiles of the inputs (the mass of the sum outside is at most `tail_mass`) and `n_std` standard deviations around the mean. Each criterion is used when the inputs provide `icdf`, or `mean` and `var`, and the union is taken. With `via="pdf"`, each input is also covered.
- **Step**: it finds a frequency `t_max` beyond which the characteristic functions are below `cf_tol`, and takes `dx = π / t_max`. With `via="cf"` the product of the characteristic functions is checked, with `via="pdf"` the largest of them. An input without characteristic function (`Beta`) is handled by halving the step until the transform of its sampled density is below `cf_tol` on the last quarter of the frequencies.
- **Points**: a power of 2.

The tolerances `n_std`, `tail_mass` and `cf_tol` move the compromise: tighter values give a wider and finer grid, hence more points and a better accuracy.

**What to expect.** The criteria protect the computation from aliasing: the values of the sum at the grid points are accurate. They do not make the grid fine for the interpolation between the points: `dx` can be of the order of the standard deviation, so `pdf`, `cdf` and `icdf` read between the points, and the cdf at the points, are only approximate (errors of a few 1e-3 for a normal of standard deviation 1). `auto_grid` trades this accuracy for comfort. When it matters, build the grid by hand.

Two more things to know:

- For a batch, `x0` and `dx` are chosen per element, and the number of points is common: the largest. The grid of an element then differs from the one it would get alone.
- A `GridError` is raised when the grid exceeds `max_n` points. The probable causes are an atom in an input, or a `cf_tol` too small. Raise the tolerance, or build the grid by hand.

### 3.2 Building the grid by hand

`FourierGrid(x0, dx, n)` holds the `n` points `x0 + dx * k`. The computation is exact for a periodic function of period `n * dx`, so the grid must satisfy two conditions (these are the ones `auto_grid` approximates):

1. **It covers the support of the sum**, and of each density with `via="pdf"`. The mass outside `[x0, x0 + n * dx)` wraps around from one edge to the other. Take `x0` below the lower end of the support of the sum, and `n * dx` larger than its width, with a few standard deviations of margin on each side.
2. **Its step is small enough** for every characteristic function to vanish at the Nyquist frequency `π / dx`. Smooth densities need few points; a density with a jump (Exponential at 0) or a peak needs a small `dx`.

Check the second condition before computing:

```python
nyquist = np.pi / grid.dx
for law in [Normal(mean=2.0, std=1.0), Exponential(mean=1.5)]:
    print(type(law).__name__, abs(law.cf(nyquist)))  # should be small
```

A smaller `dx` also makes the values between the grid points more accurate, since the result is interpolated linearly. `n` sets the cost of the FFT, in `n log n`: powers of 2 are the fastest.

`x0` and `dx` can also be arrays, for one grid per element of the result. Their shape must be broadcastable to the shape of the result:

```python
grids = FourierGrid(x0=np.array([-10.0, -10.0, 20.0]), dx=0.02, n=2**11)
far = convolve(
    [Normal(mean=[0.0, 1.0, 30.0], std=1.0), Normal(mean=0.0, std=1.0)], grids
)
```

## 4. `via="cf"` or `via="pdf"`

| | `via="cf"` (default) | `via="pdf"` |
|---|---|---|
| Inputs | Characteristic functions on the frequencies of the grid | Densities on the points of the grid |
| Requires | `cf` on every distribution | `pdf` on every distribution |
| Accuracy | Good, also for discontinuous densities | A density sampled on its jump is counted with its full value instead of half: an error of order `dx` |

Use `via="pdf"` for distributions without a characteristic function, such as `Beta`:

```python
from stats_toolbox.distribution import Beta

with_beta = convolve(
    [Beta(alpha=2.0, beta=2.0), Normal(mean=0.0, std=1.0)], grid, via="pdf"
)
```

## 5. Advanced API on arrays

`stats_toolbox.convolution.arrays` exposes the steps of the computation on arrays of values:

| Function | Computes |
|---|---|
| `fourier_transform(values, grid)` | `F(t) = ∫ f(x) e^{itx} dx` on `grid.t`: the characteristic function of a density |
| `inverse_fourier_transform(values, grid)` | `f(x) = 1/(2π) ∫ F(t) e^{-itx} dt` on `grid.x`: the density of a characteristic function. Complex output: take `.real` for a density. Not clipped: values can be slightly negative |
| `sort_frequencies(values)` | Sorts values given on `grid.t` from the FFT ordering to increasing frequencies, along axis 0 |
| `convolve_cf_values(cf_values, axis)` | Product of the characteristic functions along a batch axis |
| `convolve_pdf_values(pdf_values, grid, axis)` | Density of the sum, along a batch axis. Not clipped |

**These functions do not follow the broadcasting rule of the distributions.** Axis 0 is the axis of the grid points, and the following axes are batch axes, aligned on the right with the batch of the grid. `grid.t` is in FFT ordering, not sorted: sort the values with `sort_frequencies`.

The two routes of `convolve`, step by step:

```python
from stats_toolbox.convolution.arrays import (
    convolve_cf_values,
    convolve_pdf_values,
    inverse_fourier_transform,
)

laws = [Normal(mean=2.0, std=1.0), Exponential(mean=1.5)]

# Densities on the grid, the variables on axis 1: (2048, 2)
pdf_values = np.stack([law.pdf(grid.x) for law in laws], axis=1)
pdf_sum = convolve_pdf_values(pdf_values, grid, axis=1)  # (2048,)

# Characteristic functions on the frequencies, multiplied, then inverted
cf_values = np.stack([law.cf(grid.t) for law in laws], axis=1)
sum_cf = convolve_cf_values(cf_values, axis=1)  # (2048,)
pdf_sum_cf = inverse_fourier_transform(sum_cf, grid).real  # (2048,)
```

To evaluate a distribution with a shape on the grid, add `len(dist.shape)` unit axes on the right of the grid points with `as_grid_points`: `dist.cf(as_grid_points(grid.t, dist))` has shape `(n, *dist.shape)`. The values of a batch of grids already have their batch axes: align them on the right of the shape of the distribution.
