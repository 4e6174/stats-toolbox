# Tests: organization and guide for additions

This note describes how the tests of `stats_toolbox` are organized, and what to write when adding a distribution, a property, an engine function or a convolution function.

The goal of the tests is to stay light: each new addition should be covered in a few lines, by reusing the shared catalog of distributions, rather than by an exhaustive list of every property.

Run the tests with:

```sh
uv run pytest tests
```

## 1. Organization

Each folder answers one question:

| Folder | Question | Content |
|---|---|---|
| `test_interface/` | Do the objects respect their interface: shapes, types, errors, inputs accepted? | `test_distribution_broadcasting.py`: broadcasting rule of the distributions (see [broadcasting.md](broadcasting.md)), bounds enlarging the shape. `test_distribution_interface.py`: output types, parameters and setters, mean and var, sampling, handling of the input. `test_engine_interface.py`: shapes accepted and refused by the internal numpy engine, shape checks. `test_convolution_interface.py`: shape of the result of `convolve`, per-element grids, errors. `test_auto_grid_interface.py`: shape and errors of `auto_grid` and of its extent. `test_convolution_arrays_interface.py`: exports of `convolution.arrays`, summed axis, alignment of the grid batch |
| `test_numerical_computations/` | Are the values right, against a reference? | Values of the internal numpy engine (search, interpolation, Fourier, integration), of `convolve`, `auto_grid` and `convolution.arrays` against sums known in closed form, accuracy of LinearApprox against the Normal it discretizes, and its behavior outside its grids, estimators of the fits (`test_fit_computations.py`) |
| `test_math/` | Are the methods consistent with each other, and does each distribution satisfy its defining identities? | `test_distribution_global_consistency.py`: global consistency, properties shared by all distributions, one class per method. `test_distribution_specific_properties.py`: one or two identities per distribution |
| `test_docs.py` | Does the documentation run? | Runs the `python` blocks of `README.md` and `docs/*.md`, in order, in one namespace per file. A block opened with `` ```python notest `` is skipped |
| `test_notebooks.py` | Do the example notebooks run? | Executes the notebooks of `notebooks/` in a fresh kernel, and their `assert` check the numerical results they present. Marked `notebooks`: exclude them with `-m "not notebooks"`. The executed copy is not written back |

## 2. The catalog of distributions

`tests/conftest.py` holds `CASES`, the single list of distributions used by the interface and global consistency tests. A `Case` declares:

| Field | Meaning |
|---|---|
| `name` | Identifier, used in the test ids |
| `factory` | Builds the distribution from a dict of parameter arrays |
| `make_params` | Draws the parameters for a given shape, from a seeded generator |
| `methods` | Methods provided, among `pdf`, `cdf`, `icdf`, `cf` |
| `moments` | Whether `mean` and `var` are provided |
| `random` | `False` for a point mass, whose samples never vary: excluded from the sampling properties that need variability (moments against samples, independence of elements) |
| `shapes` | Shapes tested, `()`, `(3,)` and `(3, 4)` by default |
| `support` | `[lower, upper]` of the support, infinite bounds when unbounded |
| `mass` | Interval holding all the mass, up to ~1e-12, for the parameters drawn. `None` excludes the case from the global consistency tests |
| `precision` | Tolerances of the global consistency tests, to relax for approximated distributions |

The parameters are kept separate from the factory so that the broadcasting tests can build each element on its own, by indexing the parameters, and compare it with the batched distribution. Parameters with a leading axis that is not part of the shape (the samples of a KDE) are listed in `LEADING_AXIS_PARAMS`.

Two ways to use the catalog:

- The `built` fixture runs a test on every case and every shape: `built.dist`, `built.shape`, `built.case`, and `built.element(idx)` for an isolated element.
- `on_cases(*methods, moments=False, bounded_below=False, ...)` in `test_distribution_global_consistency.py` restricts the `built` fixture to the cases providing what a property needs (indirect parametrization on `cases_with`).

## 3. Adding a distribution

0. **Implement `_mean` and `_var`** (alongside `_pdf`, `_cdf`, `_icdf` and `_cf`), broadcastable to `shape`: `Distribution.mean` and `Distribution.var` take care of the cast and the broadcast. A moment can fail to be finite in two ways, to keep apart: if it is defined and infinite (the mean of a `LogLogistic` for `beta <= 1`), return `inf`, element by element, and document the condition; if it cannot be computed (the mean of a `TruncatedDistribution` or of a `CensoredDistribution`, which would need a numerical integral), raise `UnsupportedOperationError`.
1. **Add a `Case` to `CASES`.** The interface and global consistency are then tested on it, without writing any test.
   - Choose parameters in a moderate range, and note it in a comment if it constrains `mass`.
   - Set `support` and `mass`. `mass` must hold all the mass for every parameter drawn: the integrals of the pdf are computed on it.
   - If the formulas of the pdf or of the cdf diverge on a bound of the support (a log or a division at 0), declare the bound open in the implementation, with `@support(..., open_lower=True)`: the methods are then never called on it, and the pdf is 0 there.
   - For an approximated distribution, start with the default `Precision`, look at the errors of the failing properties, and relax only those, with a comment explaining where the error comes from and the value measured.
   - A case that is only meant for the interface tests (for instance bounds that differ per element) keeps `mass=None`.
2. **Add one or two tests to `test_distribution_specific_properties.py`.** Aim at the identity that defines the distribution, or a known limit case: Gamma of shape 1 is an Exponential, a KDE is a mixture of normals, a censored distribution has atoms at its bounds. Use small explicit parameters, without the catalog.
3. **If the distribution computes values by a numerical method**, add a test of accuracy against a reference in `test_numerical_computations/`.

## 4. Adding a global consistency property

Write one test in `test_distribution_global_consistency.py`, in the class of its section (`TestCdf`, `TestPdf`, `TestIcdf`, `TestSampling`, `TestCf`), decorated with `on_cases` on the methods it needs:

```python notest
class TestPdf:
    @on_cases("pdf", "cdf")
    def test_my_property(self, built):
        """Statement of the property."""
        case, dist = built.case, built.dist
        ...
```

The decorator stays on each method: pytest refuses to parametrize `built` both on the class and on a method, and the tests of a section do not all run on the same cases.

Add it only if it holds for every distribution providing these methods. If its tolerance must depend on the case, add a field to `Precision` with the current value as default.

## 5. Adding a function to the engine or to convolution

| Module | Values | Shapes and errors |
|---|---|---|
| `stats_toolbox._numpy_engine` | `test_numerical_computations/test_engine_computations.py` | `test_interface/test_engine_interface.py` |
| `stats_toolbox.convolution.arrays` | `test_numerical_computations/test_convolution_arrays_computations.py` | `test_interface/test_convolution_arrays_interface.py` |
| `stats_toolbox.convolution` | `test_numerical_computations/test_convolution_computations.py`, `test_auto_grid_computations.py` | `test_interface/test_convolution_interface.py`, `test_auto_grid_interface.py` |

Test the values on inputs whose result is known exactly: affine functions, normal distributions, sums of normals or of gammas of same scale. Compare the results of `convolve` at the grid points, where they do not depend on the linear interpolation of the result.

The engine is internal: its tests import its modules directly. The tests of `convolution` import the public paths.

`convolve` returns a `LinearApproxDistribution`, whose interface and consistency are tested through the catalog, with two cases (`convolved_auto_grid`, on the grid of `auto_grid`, and `convolved_fine_grid`, on a manual grid fine enough for the interpolation) to check that its choices are consistent. The values of its results are compared to closed forms, which also checks that pdf, cdf, cf and moments are consistent with each other.

## 6. Conventions

- **Docstrings state the property** tested, in one sentence.
- **Tolerances are justified.** A tolerance other than the default comes with a comment giving the source of the error and the value measured.
- **Randomness is seeded.** Parameters are drawn with `np.random.default_rng(0)`, and samples with `dist.sample(n, rng=0)`.
- **Statistical tests use 5 standard errors**, with the standard error written explicitly (for instance `5 * std / sqrt(n)` for a mean).
- **No check of computed values in `test_interface/`.** Values are only compared there to check where they land: a batched element against the same element built on its own, a broadcast mean against its source. The accuracy of a value belongs to `test_numerical_computations/`.
- **Each property is tested at one level.** A layer built on another tests only what it adds. `LinearApproxDistribution` wraps `LinearInterpolator`: the interpolation itself (exactness, NaN, repeated values, shapes of the grids) is tested on the engine, and the distribution tests only its own choices (behavior outside the grid of each method, conversions of `set_method`, broadcasting). Examples of the documentation already covered by a test are marked `notest`.
- **Shapes are tested once.** The tests of `test_math/` and `test_numerical_computations/` do not need to cross every shape of the input: the interface tests already cover them.
