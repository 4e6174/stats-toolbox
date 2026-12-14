# stats-toolbox

A toolbox to build, combine and experiment with probability distributions in Python.

stats-toolbox treats distributions as objects you can evaluate, transform and sample from. Start from a classical law, an empirical sample or a density known on a grid, then reshape it (shift, rescale, bound, mix) or combine densities on grids (sums of independent variables), and look at the result through its density, cumulative distribution, quantiles, characteristic function or random draws.

Everything works on batches: a distribution object holds an array of independent distributions, and its methods broadcast against your inputs as numpy arrays do. Comparing many parameter settings, running a sensitivity analysis or simulating a whole scenario grid takes a single call rather than a loop.

## Tools

**Distributions** (`stats_toolbox.distribution`). All share one interface: `pdf`, `cdf`, `icdf`, `cf`, `mean`, `var` and `sample`, with seed control through `rng`.

- Parametric laws: `Normal`, `Exponential`, `Gamma`, `Beta`, `LogNormal`, `LogLogistic`
- Standard laws, without parameter: `Uniform` on [0, 1] and `Dirac` at 0, both of shape `()`. Move or rescale them with `AffineTransformationDistribution`
- `KDEDistribution`: gaussian kernel density estimate from observed samples, with a fast grid approximation (`fast_estimate`)
- `LinearApproxDistribution`: distribution defined by piecewise linear approximations on grids
- `PlaceholderDistribution`: empty distribution created from its shape, whose methods (`pdf`, `cdf`, `icdf`, `cf`) and properties (`mean`, `var`) you set yourself, for example to wrap a function or build a test double
- `relax`: continuous approximation of a distribution, whose methods and moments it does not provide are approximated on a grid, see [Approximating a distribution](docs/approximation.md)
- `lighten`: light approximation of a slow distribution, whose methods are all replaced by their interpolation on a grid, see [Approximating a distribution](docs/approximation.md)

`Normal`, `Exponential`, `LogNormal` and `KDEDistribution` can be created empty and fitted in place on observed samples with `fit`, see [Fitting distributions](docs/fit.md). So can the copulas `GaussianCopula` and `ClaytonCopula`, see [Copulas](docs/copula.md).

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

**Copulas** (`stats_toolbox.copula`) describe the dependence between variables, apart from their marginal laws. Points have the axis of the dimension first, and batches work as for distributions.

- `IndependenceCopula`, `GaussianCopula` (`cdf` by scipy, slow for a large batch) and `ClaytonCopula`: `pdf`, `cdf`, `sample` and `kendall_tau`
- `GaussianCopula` and `ClaytonCopula` can be created empty and fitted in place on samples with `fit`, approximate estimators, see [Copulas](docs/copula.md)
- `JointDistribution`: copula and one marginal distribution per coordinate, with `pdf`, `cdf` and `sample`
- `pseudo_observations`: rank transform of observations to the unit interval, to fit a copula without knowing the marginals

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

## Getting started

**Start with the notebook [Getting started](notebooks/01_getting_started.ipynb)**: a tour of the main features (distributions, batches, transformations, sampling, `relax` and fitting), with figures, that you can run and modify.

Then see the tools at work on concrete cases, in [notebooks/](notebooks/). They are run by the tests:

- [Quality control of a machining line](notebooks/02_quality_control.ipynb): scrap rate of a mixture of good and worn tools, sorting (truncation) and wear alert threshold
- [Quantile mapping of a climate model](notebooks/03_quantile_mapping.ipynb): bias correction with one kernel density estimate per month, `relax` for the `icdf`, and the limit of the method on a warmer future
- [Stocking fresh products](notebooks/04_inventory.ipynb): newsvendor order from a kernel density estimate, expected profit with `relax` on a censored demand, and the bias of a history of sales
- [Project planning](notebooks/05_project_planning.ipynb): duration of a project of 8 uncertain tasks by convolution of PERT laws, probability of meeting the deadline and sensitivity of the P90 to each task
- [Reliability of a fleet of inverters](notebooks/06_reliability.ipynb): lifetime mixture, B10, remaining life, and the age of preventive replacement that minimizes the cost per year
- [Insurance capital and reinsurance](notebooks/07_insurance_capital.ipynb): capital of four branches by convolution, and the best reinsurance ceiling, as a censored law, against the margin of the reinsurer
- [Grid reserve over a year](notebooks/08_grid_reserve.ipynb): daily reserve from four seasonal sources, one convolution for 365 days, and the atom of the outages
- [Grid connection of a charging station](notebooks/09_ev_charging.ipynb): random sum of sessions from its characteristic function, `PlaceholderDistribution` and `relax`
- [Portfolio risk and tail dependence](notebooks/10_portfolio_risk.ipynb): independence, Gaussian and Clayton copulas fitted on two equity indices and compared on simulated samples and joint probability of low returns, then VaR and Expected Shortfall of the portfolio

## Documentation

- [Working with distribution shapes](docs/broadcasting.md): the broadcasting rule, recipes and good practices
- [Sums of independent variables](docs/convolution.md): choice of the grid, accuracy, advanced API on arrays
- [Piecewise linear interpolation](docs/linear_interpolation.md): grids, exactness, repeated values for icdfs, shapes
- [Fitting distributions](docs/fit.md): distributions that can be fitted on samples, estimators, rules and errors
- [Copulas](docs/copula.md): shapes, available copulas, fitting, joint distributions and errors
- [Approximating a distribution](docs/approximation.md): `relax` and `lighten`, filling the gaps of a distribution or making it fast to evaluate
- [Tests](docs/tests.md): organization of the tests, and what to write when adding a distribution
