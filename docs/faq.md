# FAQ and troubleshooting

## Using PROS

### Should I sketch on counts or on PCA?

On a reduced embedding. PROS compares rows by Euclidean distance, and on raw
or normalised counts these distances are dominated by noise. Use, for
example, 30–50 principal components, or a batch-corrected embedding (Harmony,
scVI) if you want the sketch to ignore batch differences. See
[Input data](configuration.md#input-data).

### Does the sketch keep cell-type proportions?

No, by design. A diversity-preserving sketch places rows across the whole
data, so rare populations are over-represented and abundant ones
under-represented compared with a uniform sample. That is what makes it
useful for finding and analysing rare cells. If you also need abundant
populations to keep their share, use `mix` to reserve part of the sketch for
a uniform sample (see [Keeping proportions](configuration.md#keeping-proportions-mix)),
or use a uniform sample for analyses that rely on proportions.

### Does PROS use cell-type or batch labels?

No. PROS uses only the coordinates you give it. If you need a sketch from
every sample or donor, sketch each one separately and combine the results.

### Why did I get a different sketch this time?

Every random choice is fixed by `seed` (default 0), so the same data,
settings, seed and software versions give the same sketch. A different
seed, a different PROS or NumPy version, or a different input order
(including a different set of cells) can change it. `res.config` records the
settings of a run.

### How large can the data be, and how much memory does it need?

PROS has been used on millions of rows. It keeps one copy of `X` as 64-bit
floats (rows × dimensions × 8 bytes; for example, 10 million rows × 50
dimensions is 4 GB), plus working memory for each block and the pool. The
optional `"maximin"` and `"local_swap"` refiners can allocate much larger
matrices on big pools. For AnnData files, pass the file path to
`pros.sketch_adata()` so that only the embedding is read into memory.

### Can I pass a sparse matrix?

No. PROS needs a dense matrix of finite numbers, which a reduced embedding
always is. `use_rep="X"` with a sparse `adata.X` is rejected for the same
reason.

## Error messages

### `water_filling is fused with FFT; use selector='fft' or another allocator`

The default allocator only works with the default selector. To use
`selector="scsampler_maximin"`, `"geosketch"` or `"random"`, also set
`allocator="proportional"` (or `"power"`, `"volume"`, `"uniform"`).

### `mix currently requires refiner='fft' to preserve reserved points`

`mix > 0` only works with the default refiner. Set `mix=0` to use another
refiner.

### `scsampler_maximin requires a working scsampler installation`

The scSampler package is missing or cannot be imported. Install the extra:

```bash
pip install "pros-sketch[scsampler]" "numpy<2.4"
```

The same applies to GeoSketch with the `geosketch` extra. PROS reports the
error instead of falling back to another algorithm, so that results are
never produced by a rule you did not ask for.

### scSampler fails with NumPy 2.4 or later

scSampler 1.0.2 assigns an array to a single array element, which NumPy 2.4
no longer allows. Keep NumPy below 2.4 (`pip install "numpy<2.4"`; the
`scsampler` extra does this for you). If you need a newer NumPy, the fix
proposed upstream is one line in `scsampler/uclab.py`:

```python
# before
sample_index[0] = initial_index
# after
sample_index[0] = initial_index[0]
```

With NumPy below 2.4, scSampler may print
`DeprecationWarning: Conversion of an array with ndim > 0 to a scalar`;
this warning is harmless.

### `KeyError: 'X_pca' not in adata.obsm (available: [...])`

`sketch_adata()` looks for the embedding named by `use_rep`, by default
`"X_pca"`. Run PCA first (`sc.pp.pca(adata)`), or pass the name of an
embedding that exists, which the message lists.

### `X must contain only finite values`

The matrix contains `NaN` or infinite values. Remove or impute them before
sketching.

## R and prosr

### `scsampler: not found` in `pros_config()`, or "requires a working scsampler"

This R session uses the light installation, or a Python you chose yourself.
Restart R and run `library(prosr); pros_config()` (not
`pros_config_light()`). For your own Python, install the extras into it with
pip. See [Full or light installation](r-seurat.md#full-or-light-installation).

### "pros-sketch was not found"

Another package probably started a different Python first in the same R
session. Restart R and load prosr before other Python-based packages, or run
`prosr::install_pros()` once and restart R.

### "incompatible NumPy binary version"

Your reticulate is too old for NumPy 2. Update it with
`install.packages("reticulate")`.

### Do I need to reinstall every time I start R?

No. The prosr R package stays installed, and the Python environment is
cached: later sessions reuse it in seconds. It is downloaded again only if
the cache is cleared, or the first time you switch between the full and the
light installation.

## Still stuck?

Open an issue on
[GitHub](https://github.com/LeiLi-Uchicago/PROS/issues) with the error
message, the output of `pros.__version__` (or `prosr::pros_config()`), and
the call that failed.
