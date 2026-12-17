# Evaluating a sketch

How do you know whether a sketch is good? PROS measures quality with the
**covering radius**, and can attach a **certificate** that bounds how far a
sketch is from the best possible one. Both are optional: they cost extra
passes over the full data, so they are off by default.

## The covering radius

The covering radius of a sketch is the distance from the worst-covered row
of the data to its nearest selected row:

\[
R(X, S) = \max_{x \in X} \; \min_{s \in S} \; \lVert x - s \rVert
\]

In words: every row of the data lies within distance `R` of some row of the
sketch, and at least one lies exactly that far. **Smaller is better.** A
small radius means that no region of the data, however rare, was left out.
It is the quantity that farthest-first traversal and PROS's default rules
aim to minimise (the *k-center* objective), and it is measured in the units
of `X`, so compare radii only on the same data and embedding.

To score any set of rows, from PROS or any other method:

```python
from pros.geometry import covering_radius

uniform = rng.choice(len(X), size=500, replace=False)
covering_radius(X, X[uniform])        # pass the rows themselves, not indices
covering_radius(X, X[res.indices])
```

On the 30-population example from the [Quickstart](quickstart.md), the
uniform sample has a covering radius of 35.7 and the PROS sketch 5.95: the
uniform sample leaves whole populations far from any selected row.

In R, use `CoveringRadius(obj, cells)` for a Seurat object or
`pros_covering_radius(X, idx)` for a matrix (see [R and Seurat](r-seurat.md)).

## The certificate: how far from optimal?

The best possible covering radius for `n` rows, \(\mathrm{OPT}_n\), cannot be
computed for real data (the problem is NP-hard). PROS can still bound it from
below, and so give a guaranteed upper limit on how far your sketch is from
optimal. Ask for it with `certify=True`:

```python
res = pros.sketch(X, n=500, seed=0, certify=True)

res.radius        # R(X, S): covering radius of the sketch            5.950
res.rho           # R(X, P): covering radius of the candidate pool    3.756
res.opt_lower     # a proven lower bound on OPT_n                     2.627
res.ratio_upper   # radius / opt_lower                                2.26
```

**How to read it:** `ratio_upper = 2.26` means the sketch's radius is *at
most* 2.26 times the best possible radius for 500 rows. The true ratio is
usually smaller, because `opt_lower` is a conservative bound. The bound holds
for this data and this sketch, whatever settings produced it; it is computed
*a posteriori*, after the sketch is made.

| Field | Meaning |
|---|---|
| `radius` | covering radius of the sketch, \(R(X, S)\) |
| `rho` | covering radius of the candidate pool, \(R(X, P)\); the pool is always at least as fine as the sketch |
| `opt_lower`, `opt_upper` | lower and upper bounds on \(\mathrm{OPT}_n\), from one farthest-first traversal of the full data |
| `ratio_upper` | `radius / opt_lower`: a proven upper bound on `radius / OPT_n` |
| `theory_bound` | `2 × opt_upper + 3 × rho`, a bound that holds for unmixed FFT refinement; `NaN` for other refiners |
| `bound_slack` | `radius / theory_bound`; `NaN` when `theory_bound` is |

The time spent on certification is reported separately in
`res.timings["certify"]` and is not part of `res.timings["total"]`.

!!! note "Edge cases"
    If `opt_lower` is 0 (for example, when there are at most `n` distinct
    rows), the ratio is infinite for a positive radius and undefined (`NaN`)
    when both are 0. Distances are computed in floating point, so the bounds
    are numerical, not interval-certified.

## Certifying any sketch

`pros.certificate()` certifies any set of row indices, including sketches
made by other methods:

```python
cert = pros.certificate(X, uniform)
cert["radius"], cert["ratio_upper"]          # 35.67, 13.58
```

For a sketch that you made yourself, `theory_bound` and `bound_slack` are
`NaN` unless you pass `assume_fft_refinement=True`, which asserts that the
sketch came from unmixed FFT refinement over `pool_indices`; PROS cannot check
this from indices alone. `ratio_upper` does not depend on it.

The lower bound on \(\mathrm{OPT}_n\) depends only on the data and `n`, not on
the method. When you certify several sketches of the same size, compute it
once with `pros.opt_bounds()` and reuse it:

```python
bounds = pros.opt_bounds(X, n=500)
for name, idx in {"uniform": uniform, "PROS": res.indices}.items():
    cert = pros.certificate(X, idx, opt_cache=bounds)
    print(name, round(cert["ratio_upper"], 2))
```

```text
uniform 13.58
PROS 2.26
```

## Choosing `r` automatically

`pros.choose_r()` tries oversampling ratios from a grid (by default 2, 3, 5,
8, 12 and 20) and stops at the first whose candidate pool is fine enough:
its covering radius `rho` falls below `tol` times an estimate of the target
radius.

```python
out = pros.choose_r(X, n=500, tol=0.5, seed=0)
out["r"]                # the chosen ratio
out["tolerance_met"]    # False if even the largest r did not reach tol
out["trajectory"]       # rho for every r tried
out["sketch"]           # the sketch at the chosen r, with its certificate
```

Each trial builds a sketch and measures its pool against the full data, so
this is considerably slower than a single `pros.sketch()` call. Only the
returned sketch is certified.

## Benchmarking tips

If you time PROS against other methods:

- Time the call with an external clock. `res.timings` covers the three
  stages only, and excludes input conversion, AnnData I/O and certification.
- Leave `certify=False` in timed runs, and score all methods afterwards with
  the same `covering_radius` or `certificate` call.
- Run each method once before timing, so that one-time import costs are not
  counted, and fix the number of threads (for example
  `OMP_NUM_THREADS=1`) when comparing methods.
- `examples/05_compare_optimizers.py` follows these rules; see
  [Examples](examples.md).
