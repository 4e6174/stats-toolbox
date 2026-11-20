# stats-toolbox

A toolbox to build, combine and experiment with probability distributions in Python.

stats-toolbox treats distributions as objects you can evaluate, transform and sample from. Start from a classical law, an empirical sample or a density known on a grid, then reshape it (shift, rescale, bound, mix) or combine densities on grids (sums of independent variables), and look at the result through its density, cumulative distribution, quantiles, characteristic function or random draws.

Everything works on batches: a distribution object holds an array of independent distributions, and its methods broadcast against your inputs as numpy arrays do. Comparing many parameter settings, running a sensitivity analysis or simulating a whole scenario grid takes a single call rather than a loop.

## Tools

**Distributions** (`stats_toolbox.distribution`). All share one interface: `pdf`, `cdf`, `icdf`, `cf`, `mean`, `var` and `sample`, with seed control through `rng`.

- Parametric laws: `Normal`, `Exponential`, `Gamma`, `Beta`, `Uniform`
- `KDEDistribution`: gaussian kernel density estimate from observed samples
- `LinearApproxDistribution`: distribution defined by piecewise linear approximations on grids

**Transforms** (`stats_toolbox.distribution.transforms`) build a new distribution from existing ones.

- `AffineTransformationDistribution`: `aX + b`
- `TruncatedDistribution`: conditioning on bounds, `X | a < X < b`
- `CensoredDistribution`: clipping to bounds, `min(max(X, a), b)`
- `MixtureDistribution`: weighted mixture of several distributions

**Numpy engine** (`stats_toolbox.numpy_engine`) is the computational core of the repo: batched numpy routines on functions sampled on grids, on which the distributions rely. Some of its tools are useful on their own, for instance to compute the distribution of a sum of independent variables:

- `FourierGrid`, `pdf_to_cf`, `cf_to_pdf`: Fourier inversion between density and characteristic function
- `convolve_pdf_values`, `convolve_cf_values`: convolution of densities or characteristic functions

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
from stats_toolbox.distribution.transforms import Bounds, TruncatedDistribution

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

## Documentation

- [Working with distribution shapes](docs/broadcasting.md): the broadcasting rule, recipes and good practices
- [Tests](docs/tests.md): organization of the tests, and what to write when adding a distribution
