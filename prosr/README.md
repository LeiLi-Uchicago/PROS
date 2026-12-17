# prosr: PROS sketching from R and Seurat

`prosr` lets R and Seurat users run [PROS](https://github.com/LeiLi-Uchicago/PROS)
(Partitioned and Refined Oversampling Sketch) without leaving R. It calls the
Python package [`pros-sketch`](https://pypi.org/project/pros-sketch/) through
[reticulate](https://rstudio.github.io/reticulate/), so the selected cells are
exactly those that `pros.sketch()` returns in Python with the same settings and
seed. Only the cells' coordinates (for example PCA) are passed to Python; the
expression data stay in R.

## Installation

```r
install.packages("reticulate")   # 1.41 or later recommended
# install.packages("remotes")
remotes::install_github("LeiLi-Uchicago/PROS", subdir = "prosr")
```

Then, in R:

```r
library(prosr)
pros_config()
```

**With reticulate 1.41 or later, there is no Python setup to do.** The first
time Python starts, reticulate downloads Python and the packages into a
cached environment by itself; later sessions reuse it. `pros_config()` starts
Python and shows what is installed.

### Full or light installation

| | Full (default) | Light |
|---|---|---|
| How | `library(prosr)` then `pros_config()`, or just start sketching | `library(prosr)` then `pros_config_light()` |
| Python packages | `pros-sketch` with NumPy, SciPy, scikit-learn, plus `scsampler`, `geosketch` and `scanpy` | `pros-sketch` with NumPy, SciPy, scikit-learn only |
| First setup | a few minutes | about a minute |
| Selection rules | all, including `"scsampler_maximin"` and `"geosketch"` | all except `"scsampler_maximin"` and `"geosketch"` (the defaults work) |

The choice is made when Python starts, once per R session, so call
`pros_config_light()` **right after** `library(prosr)`, before anything else
uses Python. To switch, restart R. To use the light installation every time,
put `options(prosr.light = TRUE)` in your `.Rprofile` (or set the environment
variable `PROSR_LIGHT=true`).

In the full installation, NumPy is kept below 2.4, because the current
`scsampler` release (1.0.2) does not run with NumPy 2.4 or later.

### Older reticulate, or a fixed environment

With reticulate older than 1.41, or if you prefer a permanent environment,
run once:

```r
prosr::install_pros()                  # full installation
prosr::install_pros(extras = FALSE)    # light installation
```

This creates a Python environment named `r-pros`. Restart R; from then on
prosr uses `r-pros` automatically.

### Which Python is used?

```r
prosr::pros_config()
```

shows the Python that prosr is using and whether `pros-sketch`, `scsampler`
and `geosketch` are found in it (for a Python you chose yourself, or `r-pros`,
both `pros_config()` and `pros_config_light()` only report; they change
nothing).

prosr chooses, in this order: the Python you selected yourself
(`RETICULATE_PYTHON`, or `reticulate::use_virtualenv()` /
`use_condaenv()` before `library(prosr)`; install `pros-sketch` into it with
pip); the `r-pros` environment made by `install_pros()`; otherwise the
environment that reticulate provides automatically.

### Troubleshooting

- **"pros-sketch was not found"**: another package in the same R session
  probably started a different Python first. Restart R and load prosr before
  other Python-based tools, or run `install_pros()` and restart.
- **`scsampler: not found` or "requires a working scsampler"**: this R
  session uses the light installation. Restart R and run
  `library(prosr); pros_config()`.
- **"incompatible NumPy binary version"**: update reticulate
  (`install.packages("reticulate")`); NumPy 2 needs a recent reticulate.

## Seurat

```r
library(Seurat)
library(prosr)

obj <- NormalizeData(obj) |> FindVariableFeatures() |> ScaleData() |>
  RunPCA(npcs = 50)

# A Seurat object holding the 5,000 sketched cells
sub <- SketchPROS(obj, ncells = 5000)

# Or keep all cells and mark the sketch in the metadata
obj <- SketchPROS(obj, ncells = 5000, output = "object")
table(obj$pros_sketch)

# Settings, timings (and certificate, if requested) are kept in Misc()
Misc(sub, "pros_sketch")$timings
```

`SketchPROS()` uses all dimensions of the `pca` reduction by default; choose
another with `reduction = "harmony"` or a subset with `dims = 1:30`.

### Choosing the selection rule

PROS separates *what* to select from *how* the selection is executed. Any of
the built-in rules can be used for the within-block selection and for the
global refinement:

```r
# Farthest-first traversal (default)
SketchPROS(obj, 5000)

# scSampler's maximin rule, accelerated by PROS
SketchPROS(obj, 5000, allocator = "proportional",
           selector = "scsampler_maximin", refiner = "scsampler_maximin")

# GeoSketch as the global refinement rule
SketchPROS(obj, 5000, allocator = "power", refiner = "geosketch")

pros_options()   # all accepted values, with descriptions
```

Other useful arguments: `r` (oversampling ratio, default 10), `n_blocks`
(default `"auto"`), `partitioner` (`"kmeans"`, `"pc_tree"`, `"random"`,
`"none"`), `seed`, and `certify = TRUE` for the covering radius and its
a posteriori approximation certificate.

### Comparing with Seurat's leverage-score sketch

`CoveringRadius()` scores any set of cells in the same reduction, so sketches
from different methods can be compared on equal terms:

```r
cells_pros   <- SketchPROS(obj, 5000, output = "cells", seed = 1)
cells_seurat <- colnames(SketchData(obj, ncells = 5000,
                                    method = "LeverageScore",
                                    seed = 1)[["sketch"]])

CoveringRadius(obj, cells_pros)
CoveringRadius(obj, cells_seurat)
```

A complete script, with timing and optional rare-cell-type summaries, is in
`system.file("scripts", "compare_seurat_sketch.R", package = "prosr")`.

## Plain matrices

```r
X <- matrix(rnorm(1e5 * 20), ncol = 20)
res <- pros_sketch(X, n = 1000, seed = 1)
res                       # summary
head(res$indices)         # 1-based row indices
pros_covering_radius(X, res$indices)
```

## Notes

- Indices returned to R are 1-based; the Python package uses 0-based indices.
- PROS is a geometric method: sketch on a reduced space such as PCA or
  Harmony, not on raw counts.
- Python's memory is used inside the R process; for very large data, the PCA
  matrix (N × dims, as doubles) is copied into Python.
