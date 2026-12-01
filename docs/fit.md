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
| `Normal` | `fit(samples)` | Maximum likelihood: `mean` is the empirical mean, `std` the empirical standard deviation normalized by n (biased) | At least 2 samples, not all equal |
| `KDEDistribution` | `fit(samples, kernel_std=None)` | The samples are kept, the bandwidth is `kernel_std` (the one given to `fit`, else the one kept by the distribution), or Scott's rule `1.06 * s * n^(-1/5)` (`s`: empirical std normalized by n - 1) | Given `kernel_std`: at least 1 sample. Scott's rule: at least 2 samples, not all equal |

The other parametric laws (`Gamma`, `Beta`) have no closed form maximum likelihood estimator, and cannot be fitted yet. The standard laws `Uniform` and `Dirac` have no parameter, there is nothing to fit.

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

## 5. Errors

| Error | Meaning |
|---|---|
| `NotFittedError` | The distribution is used before `fit` |
| `ShapeError` | Fewer samples than required, or a `kernel_std` that does not broadcast to the shape of the samples |
| `InvalidArgumentError` | Non finite samples, samples outside the domain (negative for an `Exponential`), or a fitted parameter that is not strictly positive: all the samples of an element are equal for a `Normal`, or a `KDEDistribution` with Scott's rule |