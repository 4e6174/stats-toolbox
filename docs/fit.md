# Fitting distributions on samples

Some distributions can be created empty and fitted in place on observed samples, with `fit`. This note lists them, the estimator each one uses, and the rules they share.

## 1. Quick start

```python
import numpy as np

from stats_toolbox.distribution import Exponential, KDEDistribution, Normal

rng = np.random.default_rng(0)
samples = rng.normal(
    loc=[1.0, 5.0], scale=[0.5, 2.0], size=(1000, 2)
)  # (n_samples, *shape)

normal = Normal().fit(samples)  # fit returns the distribution itself
normal.is_fitted  # True
normal.mean  # close to [1, 5]
normal.var  # close to [0.25, 4]

positive = Exponential().fit(np.abs(samples))
kde = KDEDistribution().fit(samples)
kde.pdf(0.0)  # shape (2,)
```

The samples have shape `(n_samples, *shape)`: the first axis indexes the observations, the others give the shape of the fitted distribution. Each element is fitted independently of the others, as in a batch (see [broadcasting.md](broadcasting.md)).

## 2. Available fits

| Distribution | Method | Estimator | Requirements |
|---|---|---|---|
| `Exponential` | `fit(samples)` | Maximum likelihood: `mean` is the empirical mean | At least 1 sample, non negative |
| `LogNormal` | `fit(samples)` | Maximum likelihood: `mu` and `sigma` are the empirical mean and standard deviation (biased, normalized by n) of the logarithm of the samples | At least 2 samples, strictly positive, not all equal |
| `Normal` | `fit(samples)` | Maximum likelihood: `mean` is the empirical mean, `std` the empirical standard deviation normalized by n (biased) | At least 2 samples, not all equal |
| `KDEDistribution` | `fit(samples, kernel_std=None)` | The samples are kept, the bandwidth is `kernel_std` (the one given to `fit`, else the one kept by the distribution), or Scott's rule `1.06 * s * n^(-1/5)` (`s`: empirical std normalized by n - 1) | Given `kernel_std`: at least 1 sample. Scott's rule: at least 2 samples, not all equal |

The copulas `GaussianCopula` and `ClaytonCopula` are fitted the same way, on samples of shape `(dim, n_samples, *shape)` in (0, 1), with approximate estimators (normal scores correlation, inversion of Kendall's tau): see [copula.md](copula.md).

The other parametric laws (`Gamma`, `Beta`, `LogLogistic`) have no closed form maximum likelihood estimator, and cannot be fitted yet. The standard laws `Uniform` and `Dirac` have no parameter, there is nothing to fit.

## 3. Rules shared by the fits

- **Empty creation.** The constructor arguments are optional. Omitting them gives a distribution that is not fitted: `is_fitted` is `False`, `repr` says so, and any use (`pdf`, `cdf`, `sample`, `params`, `mean`...) raises `NotFittedError` until `fit` is called.
- **In place.** `fit` modifies the distribution and returns it, so that `Normal().fit(samples)` builds and fits in one expression. Fitting again replaces the previous state.
- **Failure leaves the distribution unchanged.** `fit` validates the samples first: a distribution that was not fitted stays so, a fitted one keeps its previous state.
- **Same constructor, same result.** Giving the arguments to the constructor, as in `Normal(mean=0.0, std=1.0)`, builds a fitted distribution directly.

## 4. Bandwidth of the `KDEDistribution`

The bandwidth is chosen, by order of priority:

1. the `kernel_std` given to `fit`, which also replaces the one kept by the distribution: later fits use it,
2. the `kernel_std` kept by the distribution, given to the constructor or to a previous fit,
3. Scott's rule on the samples of the fit.

```python
samples = rng.normal(size=(200, 2))

KDEDistribution().fit(samples).kernel_std  # Scott's rule, one bandwidth per element

kde = KDEDistribution(kernel_std=[0.1, 0.3])  # not fitted yet
kde.fit(samples).kernel_std  # [0.1, 0.3]
kde.fit(samples, kernel_std=0.5).kernel_std  # 0.5, replaces [0.1, 0.3]
kde.fit(samples).kernel_std  # 0.5 again

KDEDistribution(
    samples
).kernel_std  # samples at construction: fitted, with Scott's rule
```

Scott's rule is the optimal bandwidth for a normal density, and tends to oversmooth multimodal ones: give a smaller `kernel_std` for those.

## 5. Fast estimate of a `KDEDistribution`

Evaluating a `KDEDistribution` averages over all its samples: a `pdf` on 4096 points costs about 30 s for 2e5 samples, and its memory grows with the number of samples. `fast_estimate` computes the estimate once on a regular grid, by linear binning of the samples and FFT, in `O(n_samples + M log M)` for `M` grid points, and returns a `LinearApproxDistribution` (see [linear_interpolation.md](linear_interpolation.md)) with `pdf`, `cdf`, `icdf`, `cf`, `mean` and `var`, so that `sample` is available.

```python
kde = KDEDistribution().fit(rng.lognormal(size=(20000, 2)))
# About 1 ms per element, against 650 ms for one pdf of the kde on 4096 points
estimate = kde.fast_estimate()
estimate.pdf(1.0)  # shape (2,), close to kde.pdf(1.0)
estimate.icdf(0.5)
estimate.sample(3, rng=rng)  # shape (3, 2)
```

| Parameter | Role |
|---|---|
| `points_per_bandwidth` | Grid points per bandwidth, 10 by default. The main accuracy knob: the error is about `(1 / points_per_bandwidth)^2` |
| `n_kernel_std` | Margin on each side of the samples, in bandwidths, 8 by default: the mass left out is about 1e-15 |
| `cf_padding` | Zero-padding factor of the Fourier transform, at least 2, 16 by default. It refines the frequencies of the `cf` as in [approximation.md](approximation.md) |
| `max_points` | Upper bound on the number of grid points. `GridError` beyond: lower `points_per_bandwidth`, or use a larger `kernel_std` (heavy tails make the range of the samples many bandwidths wide) |

Measured on one element, the largest relative error of the `pdf` against the exact estimate:

| Samples | n | dx / h | Exact | `fast_estimate` | Largest relative error |
|---|---|---|---|---|---|
| Normal | 2e4 | 0.07 | 650 ms | 0.7 ms | 1.5e-5 |
| Normal | 2e5 | 0.03 | 29 s | 4.9 ms | 1.5e-6 |
| Lognormal | 2e5 | 0.41 | 5 s | 5.3 ms | 4.0e-3 |
| Lognormal | 2e5 | 0.10 | 27 s | 3.8 ms | 2.5e-4 |

`dx` is the grid step and `h` the bandwidth. Use it when there are many samples and many evaluations, or when the estimate feeds other computations (`relax`, `convolve`, a censoring). For a few evaluations on few samples, the exact `KDEDistribution` is as fast and has no grid error.

The result is a snapshot: a later `fit` of the `KDEDistribution` does not change it. Its `mean` and `var` are the exact ones of the estimate. Its `cf` is the one of the binned samples: it agrees with the exact `cf` at low frequencies, and the kernel damps the difference at high ones. The grid has a number of points common to all the elements, so that a batch of estimates has a finer grid than its elements alone would.

## 6. Errors

| Error | Meaning |
|---|---|
| `NotFittedError` | The distribution is used before `fit` |
| `ShapeError` | Fewer samples than required, or a `kernel_std` that does not broadcast to the shape of the samples |
| `InvalidArgumentError` | Non finite samples, samples outside the domain (negative for an `Exponential`, not strictly positive for a `LogNormal`), or a fitted parameter that is not strictly positive: all the samples of an element are equal for a `Normal` or a `LogNormal`, or a `KDEDistribution` with Scott's rule |
| `GridError` | `fast_estimate` needs more grid points than `max_points` |