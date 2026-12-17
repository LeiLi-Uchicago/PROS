# Compare PROS with Seurat's leverage-score sketch (SketchData) on one
# Seurat object, evaluating both in the same PCA space.
#
# Usage: edit the settings below, then
#   Rscript compare_seurat_sketch.R
#
# Needs: Seurat (>= 5), prosr, and the Python package pros-sketch
# (prosr::install_pros()). For multi-million-cell data, store the counts as
# BPCells on-disk matrices, as Seurat recommends for SketchData.

suppressPackageStartupMessages({
  library(Seurat)
  library(prosr)
})

## ---- settings ---------------------------------------------------------------
obj_path  <- "my_object.rds"   # a Seurat object
ncells    <- 5000              # sketch size
npcs      <- 50                # PCs used for PROS and for evaluation
seeds     <- 1:3               # SketchData samples at random; use several seeds
label_col <- NULL              # optional metadata column of cell types
out_csv   <- "sketch_comparison.csv"
## ------------------------------------------------------------------------------

obj <- readRDS(obj_path)
if (!"pca" %in% Reductions(obj)) {
  obj <- NormalizeData(obj) |> FindVariableFeatures() |> ScaleData() |>
    RunPCA(npcs = npcs)
}
dims <- seq_len(npcs)

# Time one call, and report the peak memory that R's garbage collector saw
# (Python memory used through reticulate is in the same process but is not
# counted by gc(); use /usr/bin/time -v or Activity Monitor for process RSS).
timed <- function(expr) {
  invisible(gc(reset = TRUE))
  t <- system.time(val <- force(expr))[["elapsed"]]
  g <- gc()  # last column: maximum Mb used since the reset
  list(value = val, seconds = t, r_peak_gb = sum(g[, ncol(g)]) / 1024)
}

summarise_sketch <- function(method, seed, cells, run) {
  row <- data.frame(
    method = method, seed = seed, n = length(cells),
    covering_radius = CoveringRadius(obj, cells, reduction = "pca",
                                     dims = dims),
    seconds = run$seconds, r_peak_gb = run$r_peak_gb)
  if (!is.null(label_col)) {
    full <- table(obj[[label_col, drop = TRUE]])
    sub  <- table(factor(obj[[label_col, drop = TRUE]][colnames(obj) %in% cells],
                         levels = names(full)))
    rare <- names(full)[full / sum(full) < 0.005]
    row$rare_types_present <- sum(sub[rare] > 0)
    row$rare_types_total   <- length(rare)
    row$tvd <- 0.5 * sum(abs(full / sum(full) - sub / sum(sub)))
  }
  row
}

rows <- list()
for (s in seeds) {
  # Seurat leverage-score sketch (selection only; no downstream steps)
  run <- timed(SketchData(obj, ncells = ncells, method = "LeverageScore",
                          sketched.assay = "sketch", seed = s, verbose = FALSE))
  cells <- colnames(run$value[["sketch"]])
  rows[[length(rows) + 1]] <- summarise_sketch("Seurat LeverageScore", s,
                                               cells, run)

  # PROS on the same object's PCA coordinates
  run <- timed(SketchPROS(obj, ncells = ncells, reduction = "pca",
                          dims = dims, output = "cells", seed = s))
  rows[[length(rows) + 1]] <- summarise_sketch("PROS", s, run$value, run)
}

res <- do.call(rbind, rows)
print(res)
write.csv(res, out_csv, row.names = FALSE)
cat("Saved", out_csv, "\n")
