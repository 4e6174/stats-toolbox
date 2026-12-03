# Completing a distribution with `generalize`

`generalize` turns a distribution into a complete, continuous approximation of itself, with all of `pdf`, `cdf`, `icdf`, `cf`, `mean` and `var`. This note explains what it is for, then what is delegated, how the missing parts are built, the parameters and the errors.

## Purpose

Distributions do not all offer the same operations. Some have a quantity with no tractable analytic expression: a mixture has no `icdf`, a `Beta` no `cf` here, a point mass like `Dirac` no density, and a distribution wrapped from a single function (see `PlaceholderDistribution`) offers only that function. Yet the workflows of the toolbox expect more: sampling by inversion needs the `icdf`, `convolve` needs the `pdf` or the `cf`, a comparison of two laws may need their `cdf`.

`generalize` fills these gaps. It samples the distribution on a regular grid covering almost all of its probability, then rebuilds every missing method from this grid by piecewise linear interpolation, so that the result can go anywhere a distribution is expected. What the distribution already provides is kept exactly, and only the rest is approximated.

**This has a price: mathematical precision is relaxed.** The approximated parts are piecewise linear functions on a finite grid, not the original expressions, and they are exact only up to the resolution of the grid. Increasing `n_points` improves them. The point mass shows the effect well:

```python
from stats_toolbox.distribution import Dirac, generalize

dirac = generalize(Dirac())
dirac.icdf(0.3)  # 0.0, delegated: still exactly concentrated at 0
dirac.pdf(1e-9)  # about 2.5e8: strictly positive, although 1e-9 is not 0
dirac.pdf(1e-6)  # 0.0: the peak is a few 1e-9 wide
```

A `Dirac` has no density and lives on the single point 0, so it puts no mass on 1e-9. After generalization it has a density: a very narrow peak, of mass 1 and width a few 1e-9 around 0, which is positive at points other than 0. It is no longer strictly concentrated at 0. The methods `Dirac` already provides (`cdf`, `icdf`, `cf`, `mean`, `var`) stay exact, and the approximated ones are consistent with them only up to this width.

## 1. Quick start

```python
import numpy as np

from stats_toolbox.distribution import Beta, PlaceholderDistribution, generalize

# The cf of a Beta is not available: it is approximated, the other methods are kept
beta = generalize(Beta(2.0, 2.0))
beta.cf(1.0)  # close to the true value, 0.856 + 0.468j
beta.pdf(0.5)  # exactly the pdf of the Beta

# A distribution known only by its cdf: everything else is approximated
normal = PlaceholderDistribution(())
normal.set_method("cdf", lambda x: 0.5 * (1 + np.tanh(0.8 * x)))  # a logistic law
complete = generalize(normal)
complete.pdf(0.0)  # about 0.4
complete.icdf(0.5)  # about 0
complete.mean  # about 0
complete.sample(5, rng=0)  # sampling by inversion is now available
```

The result is a `PlaceholderDistribution` of the same shape as the input, named `Generalized <name>`. It is a snapshot: later changes of the input are not followed by the approximated parts.

## 2. What is delegated, what is approximated

A method or a property is *provided* if calling it does not raise `UnsupportedOperationError`. Any other error, `NotFittedError` for instance, is raised by `generalize`. At least one of `pdf`, `cdf`, `icdf` and `cf` is required.

- Provided methods and properties are delegated to the input, unchanged. If all of them are provided, no grid is built.
- The others are built by piecewise linear interpolation, as in `LinearApproxDistribution` (see [linear_interpolation.md](linear_interpolation.md)): outside the grid, `pdf` and `cf` are 0, `cdf` and `icdf` are extrapolated, and `cdf` is clipped to [0, 1].

## 3. How the missing parts are built

**Extent.** The grid covers an interval holding all but `tail_mass` of the probability, on each element. It comes from the first source available among:

| Source | Extent |
|---|---|
| `icdf` | Quantiles of levels `tail_mass / 2` and `1 - tail_mass / 2` |
| `mean` and `var` | The mean, plus or minus the quantile of the normal law of level `1 - tail_mass / 2` times the standard deviation |
| `cdf` | Doubling of the windows `[-2^k, 2^k]`, then bisection |
| `cf` | Mean and variance estimated by finite differences of the cf at 0, of step `cf_step`, then as above |
| `pdf` | Doubling of the windows `[-2^k, 2^k]` on `n_points` points until they hold the mass, then the tails are cut |

An element whose extent is narrower than `min_width` (relative to `max(1, |center|)`) is widened around its center: this is what happens for a point mass such as `Dirac`.

**Pivot.** On the regular grid of `n_points` points, the cdf `F` and the pdf `f` are taken from the first source available among `cdf`, `pdf`, `icdf` and `cf`. `F` is rescaled to go from 0 to 1, and `f` to integrate to 1. When the source does not give one of them, it is the finite difference of the other, or the inverse Fourier transform of the `cf`.

**Missing parts.** From `F` and `f`:

| Missing | Construction |
|---|---|
| `pdf`, `cdf` | `f` and `F` on the grid |
| `icdf` | The inverse of `F`, with the repeated values of its plateaus (see [linear_interpolation.md](linear_interpolation.md)) |
| `cf` | Fourier transform of `f`, zero-padded `cf_padding` times |
| `mean`, `var` | Integrals of `F` and `x F` over the grid |

## 4. Parameters

| Parameter | Default | Role |
|---|---|---|
| `n_points` | `2**10` | Points of the grid, shared by all methods |
| `tail_mass` | `1e-6` | Total probability left outside the grid, in (0, 1) |
| `cf_step` | `1e-3` | Step of the finite differences estimating the moments from the `cf` |
| `min_width` | `1e-6` | Minimal relative width of the grid |
| `cf_padding` | `16` | Zero-padding factor of the Fourier transform giving the `cf` |

**`cf_padding`.** The Fourier transform of a function on a grid of width `W` is known at frequencies spaced by `2 pi / W`, which is coarse for a narrow distribution: interpolating linearly between them is inaccurate. Padding the pdf with zeros refines the spacing to `2 pi / (cf_padding * W)`, at the price of `cf_padding * n_points` values per element. On a Beta(2, 2), the largest error on the `cf` is 0.85 without padding, 6e-3 with a factor 16 and 3e-4 with a factor 64.

## 5. Accuracy

- The values of `mean` and `var` computed from the grid ignore the mass of the tails, `tail_mass`.
- The `cf` is accurate up to the interpolation, and `cf(0)` differs from 1 by about 1e-8.
- A distribution concentrated on a point is approximated by a narrow triangular peak of width twice the step of the grid.

## 6. Errors

`InvalidArgumentError` if `n_points < 2`, `tail_mass` is not in (0, 1), `cf_step <= 0`, `min_width <= 0` or `cf_padding < 1`. `UnsupportedOperationError` if none of `pdf`, `cdf`, `icdf` and `cf` is provided. `GridError` when the grid cannot be built:

| Case | What to do |
|---|---|
| The `cdf` does not reach `tail_mass / 2` and `1 - tail_mass / 2` within `[-2^60, 2^60]` | Check that it tends to 0 and 1 |
| The `pdf` has not enough mass within `[-2^60, 2^60]` | It is too narrow for the grid or does not integrate to 1: increase `n_points`, or provide `icdf`, `cdf`, or `mean` and `var`, which avoid this search |
| The `pdf` does not integrate to 1 on the final grid, within 1e-3 | A narrow peak is undersampled: increase `n_points` |
| The extent is not finite for some element | Decrease `tail_mass`, or check the source of the extent |
| The `cdf` is constant on the grid | Check the source of the extent |
