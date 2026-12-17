# Quickstart (Python)

This page takes you from installation to a sketch you can use, first on a
plain NumPy matrix and then on an AnnData object. It assumes PROS is
[installed](installation.md). For R and Seurat, see [R and Seurat](r-seurat.md).

## Your first sketch

`pros.sketch(X, n)` takes a matrix `X` with one row per observation and
returns `n` of its rows. Here, synthetic data with 30 populations of very
different sizes, from 50,000 points down to 20:

```python
import numpy as np
import pros

rng = np.random.default_rng(0)
sizes = np.geomspace(50_000, 20, 30).astype(int)
centres = rng.normal(0, 10, size=(30, 10))
X = np.vstack([rng.normal(c, 1, size=(s, 10)) for c, s in zip(centres, sizes)])
labels = np.repeat(np.arange(30), sizes)          # which population each row is

res = pros.sketch(X, n=500, seed=0)
uniform = rng.choice(len(X), size=500, replace=False)

print("populations in the PROS sketch: ", len(np.unique(labels[res.indices])))
print("populations in a uniform sample:", len(np.unique(labels[uniform])))
```

```text
populations in the PROS sketch:  30
populations in a uniform sample: 19
```

A uniform sample of 500 rows from about 211,000 mostly misses the small
populations; the PROS sketch contains every one of them. This is what a
*diversity-preserving* sketch is for: PROS tries to place a selected row near
every part of the data, not to reproduce the population sizes.

## Using the result

`pros.sketch()` returns a `SketchResult`, a dictionary whose entries can also
be read as attributes:

```python
res.indices          # the sketch: n sorted, unique row indices (int64, 0-based)
X_sketch = X[res.indices]

res.timings          # seconds per stage: partition, stage1, stage2, total
res.config           # every setting used, including the resolved block count
res.n_blocks         # number of blocks actually used
res.pool_indices     # the candidate pool that the final selection chose from
```

The full list of fields is in the [API reference](api.md#sketchresult).

!!! info "Indices are 0-based"
    `res.indices` indexes the rows of the matrix you passed in, Python-style,
    starting at 0. In R, `prosr` converts them to 1-based indices for you.

## AnnData and Scanpy

PROS is a geometric method: it measures Euclidean distances between rows, so
it should run on a reduced embedding such as PCA, not on raw counts.
`pros.sketch_adata()` takes the embedding from `adata.obsm` (by default
`"X_pca"`). It needs the `adata` extra (`pip install "pros-sketch[adata]"`),
and the example below also uses Scanpy.

```python
import scanpy as sc
import pros

adata = sc.read_h5ad("my_data.h5ad")

# A standard preprocessing; skip it if adata already has X_pca
sc.pp.normalize_total(adata)
sc.pp.log1p(adata)
sc.pp.highly_variable_genes(adata, n_top_genes=2000)
sc.pp.pca(adata, n_comps=50)

res = pros.sketch_adata(adata, n=5_000, use_rep="X_pca", seed=0)
adata_sketch = adata[res.indices].copy()
```

Other useful forms:

```python
# Return the subset directly; the result (settings, timings) is kept in .uns["pros"]
adata_sketch = pros.sketch_adata(adata, n=5_000, seed=0, return_adata=True)

# Keep every cell and mark the sketch in .obs instead
import numpy as np
adata.obs["in_sketch"] = np.isin(np.arange(adata.n_obs), res.indices)

# Sketch on another embedding, such as a batch-corrected one
res = pros.sketch_adata(adata, n=5_000, use_rep="X_pca_harmony", seed=0)

# Sketch straight from a file: only the embedding is read into memory
res = pros.sketch_adata("my_data.h5ad", n=5_000, seed=0)
```

## Reproducibility

`seed` (default 0) fixes every random choice, so the same data, settings and
seed give the same sketch on the same software. Different seeds give
different, equally valid sketches. For a report or a paper, record the PROS
version (`pros.__version__`) and the settings in `res.config`.

## What to try next

- **Choose the sketch size.** `n` is the only argument without a default. A
  larger sketch covers the data more finely. See
  [Choosing settings](configuration.md#how-big-should-the-sketch-be).
- **Check how good the sketch is.** Add `certify=True` to get the covering
  radius and a bound on how far it can be from optimal. See
  [Evaluating a sketch](evaluation.md).
- **Change the selection rule.** For example, accelerate scSampler with
  `allocator="proportional", selector="scsampler_maximin",
  refiner="scsampler_maximin"`. See [Choosing settings](configuration.md).
- **List every option** from Python with `pros.options()`, or read the help
  with `help(pros.sketch)`.
