# stats-toolbox

A toolbox to build, combine and experiment with probability distributions in Python.

stats-toolbox treats distributions as objects you can evaluate, transform and sample from. Start from a classical law, an empirical sample or a density known on a grid, then reshape it (shift, rescale, bound, mix) or combine densities on grids (sums of independent variables), and look at the result through its density, cumulative distribution, quantiles, characteristic function or random draws.

Everything works on batches: a distribution object holds an array of independent distributions, and its methods broadcast against your inputs as numpy arrays do. Comparing many parameter settings, running a sensitivity analysis or simulating a whole scenario grid takes a single call rather than a loop.

## Tools

**Distributions** (`stats_toolbox.distribution`). All share one interface: `pdf`, `cdf`, `icdf`, `cf`, `mean`, `var` and `sample`, with seed control through `rng`.

- Parametric laws: `Normal`, `Exponential`, `Gamma`, `Beta`
- Standard laws, without parameter: `Uniform` on [0, 1] and `Dirac` at 0, both of shape `()`. Move or rescale them with `AffineTransformationDistribution`
- `KDEDistribution`: gaussian kernel density estimate from observed samples
- `LinearApproxDistribution`: distribution defined by piecewise linear approximations on grids
- `PlaceholderDistribution`: empty distribution created from its shape, whose methods (`pdf`, `cdf`, `icdf`, `cf`) and properties (`mean`, `var`) you set yourself, for example to wrap a function or build a test double
- `relax`: continuous approximation of a distribution, whose methods and moments it does not provide are approximated on a grid, see [Relaxing a distribution](docs/relax.md)

`Normal`, `Exponential` and `KDEDistribution` can be created empty and fitted in place on observed samples with `fit`, see [Fitting distributions](docs/fit.md).

**Transforms** (`stats_toolbox.transforms`) build a new distribution from existing ones.

- `AffineTransformationDistribution`: `aX + b`
- `TruncatedDistribution`: conditioning on bounds, `X | a < X < b`
- `CensoredDistribution`: clipping to bounds, `min(max(X, a), b)`
- `MixtureDistribution`: weighted mixture of several distributions

**Convolution** (`stats_toolbox.convolution`) computes the distribution of a sum of independent variables, on a grid, by Fourier methods.

- `convolve`: sum of independent distributions, returned as a `LinearApproxDistribution`
- `auto_grid`: grid of the computation, chosen from the distributions
- `FourierGrid`: regular grid of the computation, with its dual frequency grid
- `stats_toolbox.convolution.arrays`: advanced API on values sampled on a grid, `convolve_pdf_values`, `convolve_cf_values`, `fourier_transform`, `inverse_fourier_transform` and `sort_frequencies`

The numerical routines behind these tools live in `stats_toolbox._numpy_engine`, an internal module that is not part of the public API.

## Installation

Requires Python 3.12 or later.

```sh
uv add git+https://github.com/Nathan-Herzhaft/stats-toolbox
```

For development:

```sh
git clone https://github.com/Nathan-Herzhaft/stats-toolbox
cd stats-toolbox
uv sync
uv run pytest
```

## Example

```python
import numpy as np

from stats_toolbox.distribution import Normal, as_grid_points
from stats_toolbox.transforms import Bounds, TruncatedDistribution

# Three normal distributions, shape (3,)
dist = Normal(mean=[0.0, 1.0, 2.0], std=1.0)

dist.pdf(0.5)  # one point on every distribution: (3,)
x = np.linspace(-3.0, 3.0, 7)
dist.cdf(as_grid_points(x, dist))  # 7 points on every distribution: (7, 3)

# Each distribution truncated to [0, +inf)
positive = TruncatedDistribution(dist, Bounds(lower=0.0))
samples = positive.sample(1000, rng=0)  # (1000, 3)
assert (samples >= 0).all()
```

Sum of independent variables, computed on a grid that covers the support of the sum, chosen by `auto_grid` or built by hand:

```python
from stats_toolbox.convolution import FourierGrid, auto_grid, convolve
from stats_toolbox.distribution import Exponential

grid = FourierGrid(x0=-10.0, dx=0.02, n=2**11)  # covers [-10, 30.9]
total = convolve([Normal(mean=2.0, std=1.0), Exponential(mean=1.5)], grid)
total.mean  # 3.5, exact
total.cdf(5.0)  # P(X + Y <= 5)

laws = [Normal(mean=2.0, std=1.0), Exponential(mean=1.5)]
automatic = convolve(laws, auto_grid(laws))
```

Fitting on observed samples, of shape `(n_samples, *shape)`:

```python
from stats_toolbox.distribution import KDEDistribution

samples = np.random.default_rng(0).normal(
    loc=[0.0, 3.0], scale=[1.0, 2.0], size=(500, 2)
)
fitted = Normal().fit(
    samples
)  # maximum likelihood: fit modifies the distribution and returns it
fitted.mean  # close to [0, 3]
kde = KDEDistribution(kernel_std=0.3).fit(
    samples
)  # bandwidth chosen by hand instead of Scott's rule
```

## Examples

Notebooks in [notebooks/](notebooks/), run by the tests:

- [Getting started](notebooks/01_getting_started.ipynb): distributions, batches, transformations, sampling, `relax` and fitting, on a tour of the main features
- [Quality control of a machining line](notebooks/02_quality_control.ipynb): scrap rate of a mixture of good and worn tools, sorting (truncation) and wear alert threshold
- [Quantile mapping of a climate model](notebooks/03_quantile_mapping.ipynb): bias correction with one kernel density estimate per month, `relax` for the `icdf`, and the limit of the method on a warmer future

## Documentation

- [Working with distribution shapes](docs/broadcasting.md): the broadcasting rule, recipes and good practices
- [Sums of independent variables](docs/convolution.md): choice of the grid, accuracy, advanced API on arrays
- [Piecewise linear interpolation](docs/linear_interpolation.md): grids, exactness, repeated values for icdfs, shapes
- [Fitting distributions](docs/fit.md): distributions that can be fitted on samples, estimators, rules and errors
- [Relaxing a distribution](docs/relax.md): `relax`, approximating the methods and moments a distribution does not provide
- [Tests](docs/tests.md): organization of the tests, and what to write when adding a distribution
