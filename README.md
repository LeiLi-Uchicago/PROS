<h1 align="center">
  <img src="https://raw.githubusercontent.com/LeiLi-Uchicago/PROS/main/docs/assets/pros-logo.png" alt="PROS logo" width="48" height="48" align="absmiddle">
  PROS
</h1>

<p align="center">
  <strong>Partitioned and Refined Oversampling Sketches</strong><br>
  Fast, diversity-preserving sketches of large datasets. Partition. Oversample. Refine.
</p>

<p align="center">
  <a href="https://pypi.org/project/pros-sketch/"><img src="https://img.shields.io/pypi/v/pros-sketch?color=0b6650" alt="PyPI version"></a>
  <a href="https://leili-uchicago.github.io/PROS/docs/installation/"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB" alt="Python 3.10 or newer"></a>
  <a href="https://leili-uchicago.github.io/PROS/docs/r-seurat/"><img src="https://img.shields.io/badge/R-Seurat%20v5-276DC3" alt="R and Seurat v5"></a>
  <a href="https://leili-uchicago.github.io/PROS/docs/"><img src="https://img.shields.io/badge/docs-online-ee5a3a" alt="Documentation"></a>
  <a href="https://github.com/LeiLi-Uchicago/PROS/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-lightgrey" alt="MIT license"></a>
</p>

<p align="center">
  <a href="https://leili-uchicago.github.io/PROS/"><b>Website</b></a> ·
  <a href="https://leili-uchicago.github.io/PROS/docs/"><b>Documentation</b></a> ·
  <a href="https://leili-uchicago.github.io/PROS/docs/quickstart/"><b>Quickstart</b></a> ·
  <a href="https://leili-uchicago.github.io/PROS/docs/r-seurat/"><b>R / Seurat</b></a> ·
  <a href="https://github.com/LeiLi-Uchicago/PROS/issues"><b>Issues</b></a>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/LeiLi-Uchicago/PROS/main/docs/assets/pros-workflow.png" alt="PROS workflow: partition the data, oversample candidates within each block, pool them, and refine the sketch globally" width="100%">
</p>

PROS picks a small, representative subset (a **sketch**) of the rows of a large
data matrix, such as a few thousand cells out of millions, so that every part
of the data, including rare populations, stays close to some selected row.

Global sketching methods cover the data well but must look at every row;
partitioned methods are fast but make final choices inside each block. PROS
keeps the speed of partitioning and makes the local choices provisional:

1. **Partition** the data into blocks.
2. **Oversample** candidates within each block (by default 10 × the sketch size).
3. **Refine** with one global selection over the pooled candidates only.

PROS is a **framework**: the partitioner, budget allocation, local selection
rule and global refinement rule are interchangeable, and global or blockwise
versions of farthest-first traversal, scSampler and GeoSketch are special
cases of it. It works on any real-valued matrix where Euclidean distance is
meaningful, such as a PCA embedding of single-cell data.

## Installation

**Python** (3.10 or later; depends only on NumPy, SciPy and scikit-learn):

```bash
pip install pros-sketch
```

Optional extras add AnnData input and the upstream scSampler and GeoSketch
rules:

```bash
pip install "pros-sketch[adata,scsampler,geosketch]" "numpy<2.4"
```

> scSampler 1.0.2 does not run with NumPy 2.4 or later, hence `numpy<2.4`
> (the `scsampler` extra sets it for you). The default rules and GeoSketch are
> not affected.

**R / Seurat** through the [`prosr`](https://github.com/LeiLi-Uchicago/PROS/tree/main/prosr) wrapper, which runs the same
code, so results are identical:

```r
install.packages(c("reticulate", "remotes"))
remotes::install_github("LeiLi-Uchicago/PROS", subdir = "prosr")

library(prosr)
pros_config()   # sets up Python automatically (reticulate >= 1.41)
```

See the [installation guide](https://leili-uchicago.github.io/PROS/docs/installation/)
for details.

## Quick start

```python
import numpy as np
import pros

X = np.random.default_rng(0).normal(size=(100_000, 30))   # rows to sketch

res = pros.sketch(X, n=2_000, seed=0)
res.indices            # 2,000 sorted, unique row indices (0-based)
X_sketch = X[res.indices]
```

**AnnData / Scanpy** (sketch on an embedding such as PCA, not on counts):

```python
res = pros.sketch_adata(adata, n=5_000, use_rep="X_pca", seed=0)
adata_sketch = adata[res.indices].copy()
```

**Seurat:**

```r
sub <- SketchPROS(obj, ncells = 5000)                     # uses the "pca" reduction
obj <- SketchPROS(obj, ncells = 5000, output = "object")  # or mark cells in metadata
```

**Check the quality** of a sketch: `certify=True` reports its covering radius
and a proven upper bound on how far it is from the optimal sketch:

```python
res = pros.sketch(X, n=2_000, seed=0, certify=True)
res.radius, res.ratio_upper
```

## Choosing settings

The defaults are a good starting point. Every stage can be changed:

| Stage | Argument | Choices (default first) |
|---|---|---|
| Partition | `partitioner`, `n_blocks` | `kmeans`, `pc_tree`, `random`, `none`; `"auto"` or a number |
| Allocate | `allocator` | `water_filling`, `proportional`, `power`, `volume`, `uniform` |
| Oversample | `r` | candidate pool of `r × n` rows; `10` |
| Select locally | `selector` | `fft`, `scsampler_maximin`, `geosketch`, `random` |
| Refine globally | `refiner` | `fft`, `scsampler_maximin`, `geosketch`, `maximin`, `local_swap`, `none` |
| Keep proportions | `mix` | share of the sketch drawn uniformly; `0` |

For example, scSampler accelerated by PROS:

```python
pros.sketch(X, n=5_000, allocator="proportional",
            selector="scsampler_maximin", refiner="scsampler_maximin")
```

`pros.options()` lists every value from Python. The guide to
[choosing settings](https://leili-uchicago.github.io/PROS/docs/configuration/)
explains each one, with recipes, and
[evaluating a sketch](https://leili-uchicago.github.io/PROS/docs/evaluation/)
covers the covering radius and the certificate.

## Highlights

From benchmarks on five real datasets (single-cell transcriptomics,
cartography, text and network traffic) and a 9.7-million-cell PBMC atlas:

- **8–57× faster** than global scSampler, the best-covering existing method,
  with covering radii within 21%.
- **About 11 minutes** to draw a 100,000-cell sketch from 9.7 million cells.
- **2.7–5.0× enrichment** of rare immune populations over uniform sampling, in
  each of 12 donors, without cell-type labels.

Results from the accompanying manuscript, currently under review.

## Repository layout

| Folder | Contents |
|---|---|
| [`pros/`](https://github.com/LeiLi-Uchicago/PROS/tree/main/pros) | the Python package |
| [`prosr/`](https://github.com/LeiLi-Uchicago/PROS/tree/main/prosr) | the R / Seurat wrapper |
| [`docs/`](https://github.com/LeiLi-Uchicago/PROS/tree/main/docs) | documentation source ([online](https://leili-uchicago.github.io/PROS/docs/)) |
| [`examples/`](https://github.com/LeiLi-Uchicago/PROS/tree/main/examples) | short runnable scripts |
| [`tests/`](https://github.com/LeiLi-Uchicago/PROS/tree/main/tests) | automated tests |
| [`homepage/`](https://github.com/LeiLi-Uchicago/PROS/tree/main/homepage) | the project website |
| [`test_para/`](https://github.com/LeiLi-Uchicago/PROS/tree/main/test_para) | parameter experiments for the manuscript (not packaged) |

To develop PROS:

```bash
git clone https://github.com/LeiLi-Uchicago/PROS.git
cd PROS
python -m pip install -e ".[dev]"
python -m pytest
```

## Citation

*Scalable data sketching through local oversampling and global refinement*
is under review. Until it is published, please cite the software: PROS,
https://github.com/LeiLi-Uchicago/PROS (metadata in
[`CITATION.cff`](https://github.com/LeiLi-Uchicago/PROS/blob/main/CITATION.cff)).

## License

[MIT](https://github.com/LeiLi-Uchicago/PROS/blob/main/LICENSE)
