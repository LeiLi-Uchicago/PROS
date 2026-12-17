# R and Seurat

The R package **`prosr`** runs PROS from R and Seurat. It calls the Python
package through [reticulate](https://rstudio.github.io/reticulate/), so the
selected cells are exactly those that `pros.sketch()` returns in Python with
the same settings and seed. Only the cells' coordinates (for example the PCA
embedding) are passed to Python; the expression data stay in R.

## Installation

```r
install.packages(c("reticulate", "remotes"))   # reticulate 1.41 or later recommended
remotes::install_github("LeiLi-Uchicago/PROS", subdir = "prosr")
```

Then, in R:

```r
library(prosr)
pros_config()
```

With reticulate 1.41 or later, **there is no Python setup to do**. The first
time Python starts, reticulate downloads Python and the packages into a
cached environment by itself; later sessions reuse it, so you install once.
`pros_config()` starts Python and shows what is installed:

```text
Python:        /Users/you/Library/Caches/org.R-project.R/R/reticulate/uv/cache/.../bin/python
pros-sketch:   0.1.4
scsampler:     available
geosketch:     available
```

### Full or light installation

| | Full (default) | Light |
|---|---|---|
| How | `library(prosr)` then `pros_config()`, or just start sketching | `library(prosr)` then `pros_config_light()` |
| Python packages | `pros-sketch` with NumPy, SciPy, scikit-learn, plus `scsampler`, `geosketch` and `scanpy` | `pros-sketch` with NumPy, SciPy, scikit-learn only |
| First setup | a few minutes | quicker |
| Selection rules | all | all except `"scsampler_maximin"` and `"geosketch"` (the defaults work) |

The choice is made when Python starts, once per R session, so call
`pros_config_light()` **right after** `library(prosr)`, before anything else
uses Python. To switch, restart R. To use the light installation every time,
put `options(prosr.light = TRUE)` in your `.Rprofile` (or set the environment
variable `PROSR_LIGHT=true`).

### Older reticulate, or a fixed environment

With reticulate older than 1.41, or if you prefer a permanent environment,
run once and then restart R:

```r
prosr::install_pros()                  # full installation
prosr::install_pros(extras = FALSE)    # light installation
```

This creates a Python environment named `r-pros`, which prosr then uses
automatically.

### Which Python does prosr use?

prosr chooses, in this order:

1. a Python you selected yourself: `RETICULATE_PYTHON`, or
   `reticulate::use_virtualenv()` / `use_condaenv()` before `library(prosr)`
   (install `pros-sketch` into it with pip);
2. the `r-pros` environment made by `install_pros()`;
3. otherwise, the environment that reticulate provides automatically.

For the first two, `pros_config()` and `pros_config_light()` only report;
they change nothing.

## Sketching a Seurat object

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

# Only the cell names
cells <- SketchPROS(obj, ncells = 5000, output = "cells")

# Settings, timings (and the certificate, if requested) are kept in Misc()
Misc(sub, "pros_sketch")$timings
```

`SketchPROS()` uses all dimensions of the `pca` reduction by default. Choose
another reduction with `reduction = "harmony"`, or a subset of dimensions
with `dims = 1:30`. The `output` argument selects what is returned:

| `output` | Returns |
|---|---|
| `"subset"` (default) | a Seurat object with only the sketched cells |
| `"object"` | the full object, with a logical metadata column (`name`, default `"pros_sketch"`) |
| `"cells"` | a character vector of cell names |
| `"result"` | the `pros_sketch` result object, as from `pros_sketch()` |

### Choosing the selection rule

All [settings](configuration.md) of the Python package are available as
arguments, with the same names and values:

```r
# Farthest-first traversal (default)
SketchPROS(obj, 5000)

# scSampler's maximin rule, accelerated by PROS (full installation)
SketchPROS(obj, 5000, allocator = "proportional",
           selector = "scsampler_maximin", refiner = "scsampler_maximin")

# GeoSketch as the global refinement rule (full installation)
SketchPROS(obj, 5000, allocator = "power", refiner = "geosketch")

# A certificate of quality (see "Evaluating a sketch")
sub <- SketchPROS(obj, 5000, certify = TRUE)
Misc(sub, "pros_sketch")$certificate

pros_options()   # all accepted values, with descriptions
```

## Comparing with Seurat's leverage-score sketch

`CoveringRadius()` scores any set of cells in the same reduction, so
sketches from different methods can be compared on equal terms (smaller is
better; see [Evaluating a sketch](evaluation.md)):

```r
cells_pros   <- SketchPROS(obj, 5000, output = "cells", seed = 1)
cells_seurat <- colnames(SketchData(obj, ncells = 5000,
                                    method = "LeverageScore",
                                    seed = 1)[["sketch"]])

CoveringRadius(obj, cells_pros)
CoveringRadius(obj, cells_seurat)
```

A complete script, with timing and optional rare-cell-type summaries, comes
with the package:

```r
system.file("scripts", "compare_seurat_sketch.R", package = "prosr")
```

## Plain matrices

```r
X <- matrix(rnorm(1e5 * 20), ncol = 20)
res <- pros_sketch(X, n = 1000, seed = 1)
res                          # summary
head(res$indices)            # 1-based row indices
pros_covering_radius(X, res$indices)
```

## Good to know

- Indices returned to R are **1-based**; the Python package uses 0-based
  indices. prosr converts them.
- Sketch on a reduced space such as PCA or Harmony, not on raw counts.
- Python runs inside the R process. For very large data, the embedding
  matrix (cells × dimensions, as doubles) is copied into Python once.
- Problems? See [FAQ and troubleshooting](faq.md#r-and-prosr).
