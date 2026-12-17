# Python API

Everything below is available directly from `import pros`, except
`covering_radius`, which lives in `pros.geometry`. Docstrings carry the same
information: `help(pros.sketch)`.

| Function | Purpose |
|---|---|
| [`pros.sketch`](#prossketch) | sketch a coordinate matrix |
| [`pros.sketch_adata`](#prossketch_adata) | sketch an AnnData object, or an `.h5ad` file, on an embedding |
| [`pros.certificate`](#proscertificate) | certify any set of row indices |
| [`pros.opt_bounds`](#prosopt_bounds) | bounds on the optimal radius, reusable across certificates |
| [`pros.choose_r`](#proschoose_r) | pick the oversampling ratio from a grid |
| [`pros.estimate_opt_scale`](#prosestimate_opt_scale) | quick estimate of the target radius |
| [`pros.options`](#prosoptions) | print every accepted option value |
| [`pros.geometry.covering_radius`](#prosgeometrycovering_radius) | covering radius of a set of rows |

## `pros.sketch`

```python
pros.sketch(
    X, n, *,
    partitioner="kmeans", n_blocks="auto", allocator="water_filling",
    r=10.0, selector="fft", refiner="fft",
    d_intrinsic=None, alpha=0.5, refine_max_iter=25,
    mix=0.0, mix_source="pool",
    seed=0, certify=False, verbose=False,
) -> SketchResult
```

Select a diversity-preserving sketch of `n` rows of `X`. All arguments after
`n` are keyword-only.

| Parameter | Type, default | Description |
|---|---|---|
| `X` | array `(N, d)` | coordinates, one row per observation, such as 50 principal components; converted to `float64`; must be finite |
| `n` | int | sketch size, `1 ≤ n ≤ N` |
| `partitioner` | `"kmeans"` | `"kmeans"`, `"pc_tree"`, `"random"` or `"none"` (one block) |
| `n_blocks` | `"auto"` | number of blocks, or `"auto"` for `round(0.0924 × N^0.62)` clipped to [8, 1024]; values above `N` are clipped |
| `allocator` | `"water_filling"` | `"water_filling"`, `"proportional"`, `"power"`, `"volume"` or `"uniform"` |
| `r` | `10.0` | oversampling ratio, `≥ 1`; the pool holds `min(ceil(r × n), N)` rows |
| `selector` | `"fft"` | stage-1 rule: `"fft"`, `"scsampler_maximin"`, `"geosketch"` or `"random"` |
| `refiner` | `"fft"` | stage-2 rule: `"fft"`, `"scsampler_maximin"`, `"geosketch"`, `"maximin"`, `"local_swap"` or `"none"` |
| `d_intrinsic` | `None` | intrinsic dimension for `allocator="volume"`; 5 with a warning if unset |
| `alpha` | `0.5` | exponent for `allocator="power"` |
| `refine_max_iter` | `25` | maximum passes of the `"maximin"` and `"local_swap"` refiners |
| `mix` | `0.0` | fraction of the sketch drawn uniformly at random, in [0, 1]; needs `refiner="fft"` |
| `mix_source` | `"pool"` | draw the uniform part from the `"pool"` or the full `"data"` |
| `seed` | `0` | seed for every random choice |
| `certify` | `False` | also compute the [certificate](evaluation.md) (extra full-data passes) |
| `verbose` | `False` | print a one-line summary |

`allocator="water_filling"` requires `selector="fft"`. Unsupported
combinations raise `ValueError`; a missing scSampler or GeoSketch raises
`ImportError`. See [Choosing settings](configuration.md) for guidance.

### `SketchResult`

A `dict` subclass whose keys can also be read as attributes
(`res.indices` is `res["indices"]`).

| Field | Description |
|---|---|
| `indices` | the sketch: `n` sorted, unique `int64` row indices (0-based) |
| `pool_indices` | sorted indices of the stage-1 candidate pool |
| `block_labels` | `(N,)` block of each row |
| `m_per_block` | number of candidates allocated to each block |
| `n_blocks` | number of blocks actually used |
| `budget` | pool budget, `min(ceil(r × n), N)` |
| `timings` | seconds for `partition`, `stage1`, `stage2` and `total`; with `certify=True` also `certify` (not included in `total`) |
| `config` | every setting used, including `n_blocks_resolved` |
| `block_radii`, `rho_blockwise_max` | covering radius of each block's candidates, and the largest; water-filling only |
| `volume_allocator_missing_dim` | `True` if `allocator="volume"` fell back to `d_intrinsic=5` |
| `radius`, `rho`, `opt_lower`, `opt_upper`, `ratio_upper`, `theory_bound`, `bound_slack` | certificate, with `certify=True` only; see [Evaluating a sketch](evaluation.md#the-certificate-how-far-from-optimal) |

## `pros.sketch_adata`

```python
pros.sketch_adata(adata, n, use_rep="X_pca", *, return_adata=False, copy=True, **kwargs)
```

Sketch an AnnData object on one of its `obsm` embeddings. Needs the `adata`
extra.

| Parameter | Default | Description |
|---|---|---|
| `adata` | | an `AnnData`, or a path to an `.h5ad` file; a path is opened in backed mode, so only the embedding is read into memory |
| `n` | | sketch size |
| `use_rep` | `"X_pca"` | key in `adata.obsm`; `"X"` uses `adata.X` (dense only, rarely what you want) |
| `return_adata` | `False` | return the subset AnnData instead of the `SketchResult` |
| `copy` | `True` | with `return_adata=True`: return a copy with the result in `.uns["pros"]`; `False` returns a view without it (not allowed for file input) |
| `**kwargs` | | passed to [`pros.sketch`](#prossketch): `seed`, `r`, `certify`, ... |

Raises `KeyError`, listing the available keys, if `use_rep` is not in
`adata.obsm`.

## `pros.certificate`

```python
pros.certificate(X, sketch_indices, pool_indices=None, seed=0,
                 opt_cache=None, *, assume_fft_refinement=False) -> dict
```

Certify any sketch. Returns `n`, `radius`, `rho`, `opt_lower`, `opt_upper`,
`ratio_upper`, `rho_over_opt`, `theory_bound`, `bound_slack` and `timings`.
Pass the result of [`pros.opt_bounds`](#prosopt_bounds) as `opt_cache` to
reuse the bounds across sketches of the same size. `theory_bound` and
`bound_slack` are `NaN` unless `assume_fft_refinement=True` (you assert that
the sketch came from unmixed FFT refinement over `pool_indices`).

## `pros.opt_bounds`

```python
pros.opt_bounds(X, n, seed=0) -> dict
```

Lower (`opt_lower`) and upper (`opt_upper`) bounds on the optimal covering
radius for `n` rows, from one farthest-first traversal of `X`. The result
includes a fingerprint of `X`, so it cannot be reused on other data.

## `pros.choose_r`

```python
pros.choose_r(X, n, tol=0.5, r_grid=(2.0, 3.0, 5.0, 8.0, 12.0, 20.0),
              seed=0, **sketch_kwargs) -> dict
```

Try each `r` in `r_grid` and stop at the first whose pool radius `rho` is at
most `tol` times [`estimate_opt_scale`](#prosestimate_opt_scale). Returns
`r`, `sketch` (certified), `target_radius`, `trajectory` (one entry per `r`
tried), `tol` and `tolerance_met`. Other arguments are passed to
`pros.sketch`, except `r` and `certify`.

## `pros.estimate_opt_scale`

```python
pros.estimate_opt_scale(X, n, subsample=30_000, seed=0) -> float
```

A quick estimate (not a bound) of the target covering radius, from a
farthest-first traversal of a random subsample. Biased low; used by
`choose_r`.

## `pros.options`

```python
pros.options(category=None) -> None
```

Print the accepted values of `partitioner`, `n_blocks`, `allocator`,
`selector`, `refiner` and `mix_source`, with a short description, or only
those of one `category`.

## `pros.geometry.covering_radius`

```python
from pros.geometry import covering_radius
covering_radius(X, centres) -> float
```

The covering radius \(\max_i \min_j \lVert x_i - c_j \rVert\) of `centres`
over `X`. Pass the selected rows themselves (`X[idx]`), not their indices.

## R functions

The `prosr` package exposes the same functionality to R:

| R function | Python equivalent |
|---|---|
| `SketchPROS(object, ncells, ...)` | `pros.sketch` on a Seurat reduction |
| `pros_sketch(X, n, ...)` | `pros.sketch`, with 1-based indices |
| `CoveringRadius(object, cells)` | `covering_radius` on a Seurat reduction |
| `pros_covering_radius(X, idx)` | `covering_radius` |
| `pros_options()` | `pros.options` |
| `pros_config()`, `pros_config_light()`, `install_pros()` | Python setup |

See [R and Seurat](r-seurat.md) and the R help pages (`?SketchPROS`).

## Stability

The functions on this page are the public API. Other modules of the package
may change between versions; use them for experiments only.
