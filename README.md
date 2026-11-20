# stats-toolbox

Batches of probability distributions with a numpy-like interface: `pdf`, `cdf`, `icdf`, `cf` and sampling broadcast against your inputs like numpy arrays do.

- Parametric laws: `Normal`, `Exponential`, `Gamma`, `Beta`, `Uniform`
- Non-parametric: `KDEDistribution`, `LinearApproxDistribution`
- Transforms: affine transformation, truncation, censoring, mixture
- A numpy engine for densities on grids: Fourier inversion, convolution, linear interpolation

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
