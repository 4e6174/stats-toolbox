# Approximating a distribution on a grid

`relax` and `lighten` approximate a distribution on a regular grid, and rebuild its methods from this grid by piecewise linear interpolation. `relax` fills the gaps of a distribution, `lighten` makes it fast to evaluate. This note explains what they are for, how to choose, how the grid approximation is built, the parameters, the accuracy and the errors.

## Purpose

Workflows of probabilistic computation often need to access a whole set of methods on the same distribution: density, cumulative distribution, quantiles, characteristic function, moments. Many distributions cannot provide all of them in closed form, or cannot at all: some quantity has no tractable analytic expression, or is not defined for the kind of object considered. For instance:

- a mixture has no `icdf`, and a `Beta` has no `cf` in this repo;
- a point mass like `Dirac` has no density;
- a distribution defined by a list of quantiles, typically the output of a quantile regression, offers only a `cdf` or `icdf` interpolated between them, with no density, no `cf` and no moments.
- a distribution wrapped from a single function (see `PlaceholderDistribution`) offers only that function;

Others provide everything but are slow: a deep stack of transforms (a censored mixture of truncated laws), a mixture with many components, a kernel density estimate on many samples, or a function wrapped by `PlaceholderDistribution` that is costly to evaluate. Every call to `pdf`, `cdf`, `icdf` or `cf` goes through the whole stack again.

Yet computation steps of a workflow may need exactly what is missing: sampling by inversion needs the `icdf`, `convolve` needs the `pdf` or the `cf`, a comparison of two laws or the computation of a risk measure may need their `cdf` or their moments, etc.

`relax` fills these gaps. It approximates the distribution on a regular grid covering almost all of its probability, then rebuilds every missing method from this grid by piecewise linear interpolation, so that the result can go anywhere a continuous distribution is expected. What the distribution already provides is kept exactly, and only the rest is approximated. `lighten` evaluates the distribution once on this grid and keeps only the interpolated grids: every later call is an interpolation, whatever the cost of the original.

**This has a price: mathematical precision is relaxed.** The approximated parts are piecewise linear functions on a finite grid, not the original expressions, and they are exact only up to the resolution of the grid. Increasing `n_points` improves them. The point mass shows the effect well:

```python
from stats_toolbox.distribution import Dirac, relax

dirac = relax(Dirac())
dirac.icdf(0.3)  # 0.0, delegated: still exactly concentrated at 0
dirac.pdf(1e-9)  # about 2.5e8: strictly positive, although 1e-9 is not 0
dirac.pdf(1e-6)  # 0.0: the peak is a few 1e-9 wide
```

A `Dirac` has no density and lives on the single point 0, so it puts no mass on 1e-9. After relaxation it has a density: a very narrow peak, of mass 1 and width a few 1e-9 around 0, which is positive at points other than 0. It is no longer strictly concentrated at 0. The methods `Dirac` already provides (`cdf`, `icdf`, `cf`, `mean`, `var`) stay exact, and the approximated ones are consistent with them only up to this width.

## 1. Quick start

`relax`:

```python
import numpy as np

from stats_toolbox.distribution import (
    Beta,
    LinearApproxDistribution,
    PlaceholderDistribution,
    relax,
)

# The cf of a Beta is not available: it is approximated, the other methods are kept
beta = relax(Beta(2.0, 2.0))
beta.cf(1.0)  # close to the true value, 0.856 + 0.468j
beta.pdf(0.5)  # exactly the pdf of the Beta

# A distribution known only by its cdf: everything else is approximated
unknown = PlaceholderDistribution(())
unknown.set_method("cdf", lambda x: 0.5 * (1 + np.tanh(0.8 * x)))  # a logistic law
relaxed = relax(unknown)
relaxed.pdf(0.0)  # about 0.4
relaxed.icdf(0.5)  # about 0
relaxed.mean  # about 0
relaxed.sample(5, rng=0)  # sampling by inversion is now available

# A cdf defined by a list of quantiles, as the output of a quantile regression: cdf(quantile) = level
levels = np.array([0.05, 0.25, 0.5, 0.75, 0.95])
quantiles = np.array([-1.6, -0.7, 0.0, 0.7, 1.6])
quantile_reg = LinearApproxDistribution(())
quantile_reg.set_method("cdf", quantiles, levels)
relaxed = relax(quantile_reg)
relaxed.pdf(0.35)  # about 0.357, the slope of the cdf between the quantiles 0.0 and 0.7
relaxed.icdf(0.9)  # about 1.37
relaxed.mean  # about 0
relaxed.cf(0.5)  # about 0.89
relaxed.icdf(
    0.999
)  # about 1.82: beyond the extreme quantiles, the cdf is extended linearly up to 0 and 1
```

`lighten`:

```python
import time

from stats_toolbox.distribution import Gamma, lighten
from stats_toolbox.transforms import Bounds, CensoredDistribution, MixtureDistribution

# A stack of transforms: every call to the cdf goes through the censoring and the mixture
mixture = MixtureDistribution(
    [Gamma(2.0, 5.0), Gamma(3.0, 20.0), Gamma(5.0, 8.0)], [0.5, 0.3, 0.2]
)
censored = CensoredDistribution(mixture, Bounds(lower=2.0, upper=100.0))
light = lighten(censored)  # evaluated once on a grid

x = np.linspace(0.0, 100.0, 100_000)
for dist in (censored, light):  # the lightened one is about 10 times faster
    start = time.perf_counter()
    dist.cdf(x)
    print(f"{dist.name}: {time.perf_counter() - start:.4f} s")

light.cdf(50.0)  # close to censored.cdf(50.0), up to the interpolation
light.icdf(0.9)  # available, although the mixture has no icdf
light.sample(5, rng=0)
```

## 2. `relax` or `lighten`

| | `relax` | `lighten` |
|---|---|---|
| Result | `PlaceholderDistribution`, named `Relaxed <name>` | `LinearApproxDistribution`, named `Light <name>` |
| Methods and properties provided by the input | Delegated, exact | Replaced by their interpolation, except `mean` and `var`, read once from the input |
| Missing ones | Interpolated | Interpolated |
| Cost of a later call | That of the input for the delegated methods | An interpolation |
| If everything is provided | No grid is built | The grid is built |
| Purpose | Fill the gaps, keep exactness | Speed |

Both results have the shape of the input, and are snapshots: later changes of the input (a new `fit`) are not followed by the approximated parts, nor by anything in the result of `lighten`.

A method or a property is *provided* if calling it does not raise `UnsupportedOperationError`. Any other error, `NotFittedError` for instance, is raised by `relax` and `lighten`. At least one of `pdf`, `cdf`, `icdf` and `cf` is required.

The approximated methods are piecewise linear, as in `LinearApproxDistribution` (see [linear_interpolation.md](linear_interpolation.md)): outside the grid, `pdf` and `cf` are 0, `cdf` and `icdf` are extrapolated, and `cdf` is clipped to [0, 1]. `sample` is available as soon as `icdf` is.

## 3. How the grid approximation is built

**Extent.** The grid covers an interval holding all but `tail_mass` of the probability, on each element. It comes from the first source available among:

| Source | Extent |
|---|---|
| `icdf` | Quantiles of levels `tail_mass / 2` and `1 - tail_mass / 2` |
| `cdf` | Doubling of the windows `[-2^k, 2^k]`, then bisection |
| `pdf` | Doubling of the windows `[-2^k, 2^k]` on `n_points` points until they hold the mass, then the tails are cut |
| `mean` and `var` | The mean, plus or minus the quantile of the normal law of level `1 - tail_mass / 2` times the standard deviation |
| `cf` | Mean and variance estimated by finite differences of the cf at 0, of step `cf_step`, then as above |

The sources are ordered from the most faithful to the roughest. The first three look at the distribution itself. The moments only place the extent as a normal law with the same mean and variance would, which is too short for the tail of a skewed or heavy-tailed distribution: this is why they come after.

An element whose extent is narrower than `min_width` (relative to `max(1, |center|)`) is widened around its center: this is what happens for a point mass such as `Dirac`.

**Pivot.** On the regular grid of `n_points` points, the cdf `F` and the pdf `f` are taken from the first source available among `cdf`, `pdf`, `icdf` and `cf`. `F` is rescaled to go from 0 to 1, and `f` to integrate to 1. When the source does not give one of them, it is the finite difference of the other, or the inverse Fourier transform of the `cf`.

**Interpolated parts.** From `F` and `f`:

| Part | Construction |
|---|---|
| `pdf`, `cdf` | `f` and `F` on the grid |
| `icdf` | The inverse of `F`, with the repeated values of its plateaus (see [linear_interpolation.md](linear_interpolation.md)) |
| `cf` | Fourier transform of `f`, zero-padded `cf_padding` times |
| `mean`, `var` | Integrals of `F` and `x F` over the grid. `lighten` keeps those of the input when it provides them |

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

- `lighten` rebuilds the `cf` from `f`, even when the input provides it. For a distribution with an atom, whose `cf` `relax` keeps exactly, the atom becomes a narrow peak of the grid.
- The values of `mean` and `var` computed from the grid ignore the mass of the tails, `tail_mass`.
- The `cf` is accurate up to the interpolation, and `cf(0)` differs from 1 by about 1e-8, also for a distribution with an atom at a bound of the grid (censored): the end points of the pdf count for half in the Fourier transform, as in the trapezoidal rule that normalizes it.
- The interpolation of the `cf` is linear between frequencies spaced by `2 pi / (cf_padding * width of the grid)`: for a distribution whose standard deviation is a sizable fraction of the width of its grid, it biases the quantiles of a convolution in the tails, and `cf_padding` must be raised (64 or more), see §4.
- A distribution concentrated on a point is approximated by a narrow triangular peak of width twice the step of the grid.

## 6. Errors

The errors are those of `relax` and `lighten`. `InvalidArgumentError` if `n_points < 2`, `tail_mass` is not in (0, 1), `cf_step <= 0`, `min_width <= 0` or `cf_padding < 1`. `UnsupportedOperationError` if none of `pdf`, `cdf`, `icdf` and `cf` is provided. `GridError` when the grid cannot be built:

| Case | What to do |
|---|---|
| The `cdf` does not reach `tail_mass / 2` and `1 - tail_mass / 2` within `[-2^60, 2^60]` | Check that it tends to 0 and 1 |
| The `pdf` has not enough mass within `[-2^60, 2^60]` | It is too narrow for the grid or does not integrate to 1: increase `n_points`, or provide `icdf` or `cdf`, which avoid this search |
| The `pdf` does not integrate to 1 on the final grid, within 1e-3 | A narrow peak is undersampled: increase `n_points` |
| The extent is not finite for some element | Decrease `tail_mass`, or check the source of the extent |
| The `cdf` is constant on the grid | Check the source of the extent |

The only difference: when the input provides everything, `relax` returns without building a grid, so it cannot raise a `GridError`, while `lighten` always builds it.
