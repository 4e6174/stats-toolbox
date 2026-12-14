# Copulas

A copula describes the dependence between random variables, apart from their marginal laws: it is a joint distribution on [0, 1]^d whose margins are uniform. Combined with one distribution per coordinate, it gives a joint distribution (Sklar's theorem). This note covers the copulas, their shape conventions, how to fit them on samples, and `JointDistribution`.

## 1. Quick start

```python
import numpy as np

from stats_toolbox.copula import (
    ClaytonCopula,
    GaussianCopula,
    JointDistribution,
    pseudo_observations,
)
from stats_toolbox.distribution import Gamma, Normal

rng = np.random.default_rng(0)

clayton = ClaytonCopula(theta=2.0, dim=2)
clayton.pdf([0.2, 0.3])  # density at u = (0.2, 0.3)
clayton.cdf([0.2, 0.3])
u = clayton.sample(1000, rng=rng)  # shape (2, 1000)

gaussian = GaussianCopula([[1.0, 0.6], [0.6, 1.0]])
gaussian.kendall_tau  # shape (2, 2, ), 2 / pi * arcsin(0.6) off the diagonal

# A joint distribution: a copula and one marginal per coordinate
joint = JointDistribution(gaussian, [Normal(0.0, 1.0), Gamma(2.0, 1.0)])
joint.pdf([0.5, 1.5])
joint.sample(1000, rng=rng)  # shape (2, 1000)
```

## 2. Shapes

A copula has a `shape` (a batch of independent copulas, as for a distribution, see [broadcasting.md](broadcasting.md)) and a dimension `dim >= 2`. **The axis of the dimension is always the axis 0**, on the left, and the batch stays aligned on the right.

| Object | Shape |
|---|---|
| Point `u` given to `pdf` and `cdf` | `(dim, *rest)`, `rest` broadcasting with `copula.shape` |
| Output of `pdf` and `cdf` | `broadcast(rest, copula.shape)` |
| `sample(n)` and `sample_broadcast(n, shape)` | `(dim, n, *shape)` |
| Correlation matrix `corr` of a `GaussianCopula` | `(dim, dim, *shape)` |
| `kendall_tau` | `(dim, dim, *shape)` |

`u[i]` can be passed as is to `marginals[i].cdf(...)` or `.icdf(...)`, and `u1, u2 = u` unpacks the coordinates.

`pdf` is 0 as soon as a coordinate is outside the open interval (0, 1). `cdf` is evaluated on the coordinates clipped to [0, 1].

## 3. Available copulas

| Copula | Parameters | `pdf` | `cdf` | `sample` | `kendall_tau` | `fit` |
|---|---|---|---|---|---|---|
| `IndependenceCopula(dim)` | none | yes | yes | yes | yes | nothing to fit |
| `GaussianCopula(corr)` | `corr`, shape `(dim, dim, *shape)`: symmetric, unit diagonal, positive definite | yes | yes, by `scipy`, for a copula of shape `()` only: `UnsupportedOperationError` for a batch | yes | yes | yes |
| `ClaytonCopula(theta, dim)` | `theta > 0`, lower tail dependence | yes | yes | yes | yes | yes |

The `cdf` of the `GaussianCopula` is the one of the multivariate normal law at `Phi^-1(u)`, computed by `scipy.stats.multivariate_normal.cdf`, in any dimension. Three things to know:

- **Accuracy.** The algorithm is a quasi-Monte-Carlo one (Genz), with the default tolerance of scipy, of the order of 1e-5. In dimension 2 it is much more accurate in practice.
- **Reproducibility.** The algorithm is random: the copula seeds it with a fixed value, so that two calls with the same points give the same values. The error is a fixed perturbation, not a noise that averages out.
- **Cost and batches.** Measured, 1000 points cost about 15 ms in dimension 2 and 0.7 s in dimension 3, and the cost grows with the dimension. scipy takes one correlation matrix: the `cdf` is only available for a copula of shape `()`, and a batch raises `UnsupportedOperationError`. Build one copula per element, or evaluate the elements one by one.

The scores of the points at 0 or 1 are infinite: they are clipped to ±10, which changes the cdf by about 1e-23.

## 4. Fitting

`GaussianCopula` and `ClaytonCopula` can be created empty and fitted in place, with the rules of [fit.md](fit.md). The samples have shape `(dim, n_samples, *shape)`, and are on the scale of the copula, in (0, 1). When the marginals are unknown, `pseudo_observations` rank-transforms observations of any scale: it returns `rank / (n + 1)` along the observations, with the mean rank for ties.

```python
observations = joint.sample(2000, rng=rng)  # any scale
pseudo = pseudo_observations(observations)  # in (0, 1)

GaussianCopula().fit(pseudo).corr  # close to [[1, 0.6], [0.6, 1]]
ClaytonCopula().fit(pseudo).theta  # theta of a clayton with the same Kendall's tau
```

Both estimators are approximate, and neither does a numerical optimization:

- `GaussianCopula.fit`: the correlation matrix is the empirical correlation of the normal scores `Phi^-1(u)`. It is the usual approximation of the maximum likelihood, not the maximum likelihood itself.
- `ClaytonCopula.fit`: inversion of Kendall's tau, `theta = 2 tau / (1 - tau)`, with `tau` the mean of the Kendall's tau of the pairs of coordinates. It is a method of moments: consistent, but less efficient than the maximum likelihood for a strong dependence. The Clayton copula only models a positive dependence: samples with a non positive `tau` are refused.

The dimension of both copulas is taken from the samples: `ClaytonCopula(theta, dim)` is given both or none, `ClaytonCopula()` being the one to fit.

## 5. Joint distribution

`JointDistribution(copula, marginals)` takes a copula and `copula.dim` distributions. It is not a `Distribution`: points have shape `(dim, *rest)` as for a copula, and `shape` is the broadcast shape of the copula and of the marginals.

| Method | Result | Requires |
|---|---|---|
| `pdf(x)` | `c(F_1(x_1), ..., F_d(x_d)) * prod_i f_i(x_i)` | `pdf` and `cdf` of the marginals |
| `cdf(x)` | `C(F_1(x_1), ..., F_d(x_d))` | a copula with a `cdf`, so not a batch of `GaussianCopula` |
| `sample(n, rng)` | shape `(dim, n, *shape)` | `icdf` of every marginal, see `relax` in [approximation.md](approximation.md) |
| `mean`, `var` | moments of the marginals, shape `(dim, *shape)` | |

## 6. Errors

| Error | Meaning |
|---|---|
| `ShapeError` | A point without an axis 0 of size `dim`, a `corr` that is not `(dim, dim, ...)`, or samples to fit without an axis 0 of size at least 2 or with too few observations (at least `dim + 1` for a `GaussianCopula`, 2 for a `ClaytonCopula`) |
| `BroadcastError` | `rest` does not broadcast with the shape of the copula |
| `InvalidArgumentError` | `dim` below 2, only one of `theta` and `dim` given to `ClaytonCopula`, `theta` not strictly positive, a `corr` not symmetric, without unit diagonal or not positive definite, non finite samples, samples outside (0, 1) for a `GaussianCopula`, a constant coordinate, or a non positive Kendall's tau for a `ClaytonCopula` |
| `UnsupportedOperationError` | `cdf` of a batch of `GaussianCopula`, `sample` of a `JointDistribution` whose marginals have no `icdf` |
| `NotFittedError` | A copula created empty is used before `fit` |
