.need_seurat_object <- function() {
  if (!requireNamespace("SeuratObject", quietly = TRUE)) {
    stop("This function needs the 'SeuratObject' package.", call. = FALSE)
  }
}

.get_embedding <- function(object, reduction, dims) {
  .need_seurat_object()
  if (!reduction %in% SeuratObject::Reductions(object)) {
    stop("Reduction '", reduction, "' not found. Available: ",
         paste(SeuratObject::Reductions(object), collapse = ", "),
         ". Run Seurat::RunPCA() first, or set 'reduction'.", call. = FALSE)
  }
  emb <- SeuratObject::Embeddings(object, reduction = reduction)
  if (is.null(dims)) dims <- seq_len(ncol(emb))
  if (any(dims < 1L | dims > ncol(emb))) {
    stop("'dims' must lie within 1:", ncol(emb), " for reduction '",
         reduction, "'.", call. = FALSE)
  }
  emb[, dims, drop = FALSE]
}

#' Sketch a Seurat object with PROS
#'
#' Selects `ncells` cells from a Seurat object with PROS, using the cell
#' coordinates of a dimensional reduction (PCA by default). The selection is
#' computed by the Python package `pros-sketch`.
#'
#' @param object A Seurat object.
#' @param ncells Number of cells to select.
#' @param reduction Name of the dimensional reduction to sketch on.
#' @param dims Dimensions of the reduction to use; all by default.
#' @param output What to return: `"subset"` (default) a Seurat object of the
#'   selected cells; `"object"` the full object, with a logical metadata
#'   column named `name` that marks the selected cells; `"cells"` the selected
#'   cell names; `"result"` the [pros_sketch()] result with a `cells` element.
#' @param name Metadata column (for `output = "object"`) and `misc` slot under
#'   which the run's settings, timings and certificate are stored.
#' @param seed Random seed.
#' @param ... Further arguments passed to [pros_sketch()], such as `r`,
#'   `n_blocks`, `partitioner`, `allocator`, `selector`, `refiner` or
#'   `certify`.
#'
#' @return See `output`.
#'
#' @details Sketching works on the cells' coordinates alone, so the
#'   expression data are never loaded into Python. For the subset, settings,
#'   timings and any certificate are kept in `Misc(object, name)`.
#'
#' @examples
#' \dontrun{
#' library(Seurat)
#' obj <- NormalizeData(obj) |> FindVariableFeatures() |> ScaleData() |>
#'   RunPCA(npcs = 50)
#'
#' sub <- SketchPROS(obj, ncells = 5000)
#'
#' # Keep every cell and mark the sketch instead
#' obj <- SketchPROS(obj, ncells = 5000, output = "object")
#' table(obj$pros_sketch)
#'
#' # Use GeoSketch as the global refinement rule
#' sub <- SketchPROS(obj, ncells = 5000, allocator = "power",
#'                   refiner = "geosketch")
#' }
#' @export
SketchPROS <- function(object, ncells = 5000L, reduction = "pca", dims = NULL,
                       output = c("subset", "object", "cells", "result"),
                       name = "pros_sketch", seed = 0L, ...) {
  output <- match.arg(output)
  emb <- .get_embedding(object, reduction, dims)
  res <- pros_sketch(emb, n = ncells, seed = seed, ...)
  cells <- rownames(emb)[res$indices]
  res$cells <- cells
  if (output == "cells") return(cells)
  if (output == "result") return(res)

  info <- res[setdiff(names(res), c("indices", "pool_indices", "cells",
                                    "block_labels"))]
  info$reduction <- reduction
  info$dims <- if (is.null(dims)) seq_len(ncol(emb)) else dims
  info$pros_version <- pros_version()

  if (output == "object") {
    object[[name]] <- colnames(object) %in% cells
    SeuratObject::Misc(object, slot = name) <- info
    return(object)
  }
  sub <- subset(object, cells = cells)
  SeuratObject::Misc(sub, slot = name) <- info
  sub
}

#' Covering radius of a set of cells
#'
#' Largest distance, in a dimensional reduction, from any cell of `object` to
#' its nearest cell in `cells`. Use it to compare sketches from different
#' methods, for example PROS and Seurat's leverage-score sketch, on equal
#' terms. Lower is better.
#'
#' @param object A Seurat object holding all cells.
#' @param cells Names of the selected cells.
#' @param reduction Name of the dimensional reduction.
#' @param dims Dimensions to use; all by default.
#' @return A single number.
#' @examples
#' \dontrun{
#' CoveringRadius(obj, SketchPROS(obj, 5000, output = "cells"))
#' }
#' @export
CoveringRadius <- function(object, cells, reduction = "pca", dims = NULL) {
  emb <- .get_embedding(object, reduction, dims)
  idx <- match(cells, rownames(emb))
  if (anyNA(idx)) {
    stop(sum(is.na(idx)), " of the given cells are not in the object.",
         call. = FALSE)
  }
  pros_covering_radius(emb, idx)
}
