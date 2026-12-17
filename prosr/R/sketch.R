# Arguments of pros.sketch() that Python expects as integers.
.pros_int_args <- c("seed", "refine_max_iter")

.to_py_args <- function(args) {
  for (nm in intersect(names(args), .pros_int_args)) {
    args[[nm]] <- as.integer(args[[nm]])
  }
  if (!is.null(args$n_blocks) && !identical(args$n_blocks, "auto")) {
    args$n_blocks <- as.integer(args$n_blocks)
  }
  for (nm in c("r", "alpha", "mix", "d_intrinsic")) {
    if (!is.null(args[[nm]])) args[[nm]] <- as.numeric(args[[nm]])
  }
  args
}

.check_matrix <- function(X) {
  if (is.data.frame(X)) X <- as.matrix(X)
  if (!is.matrix(X) || !is.numeric(X)) {
    stop("'X' must be a numeric matrix (rows = observations, columns = ",
         "dimensions).", call. = FALSE)
  }
  if (anyNA(X) || any(!is.finite(X))) {
    stop("'X' contains missing or non-finite values.", call. = FALSE)
  }
  storage.mode(X) <- "double"
  X
}

#' Draw a PROS sketch from a coordinate matrix
#'
#' Selects `n` rows of `X` with PROS (Partitioned and Refined Oversampling
#' Sketch). The computation is done by the Python package `pros-sketch`
#' through 'reticulate', so results are identical to those of
#' `pros.sketch()` in Python with the same arguments and seed.
#'
#' @param X Numeric matrix with observations in rows and dimensions in
#'   columns, typically principal components.
#' @param n Number of rows to select.
#' @param partitioner Stage-1 partitioning: `"kmeans"` (default), `"pc_tree"`,
#'   `"random"` or `"none"` (a single global block).
#' @param n_blocks Number of blocks, or `"auto"` (default) for the
#'   package's empirical rule.
#' @param allocator How the candidate budget is split among blocks:
#'   `"water_filling"` (default), `"proportional"`, `"power"`, `"volume"` or
#'   `"uniform"`.
#' @param r Oversampling ratio; the candidate pool holds `min(r * n, N)` rows.
#' @param selector Within-block selection rule: `"fft"` (default),
#'   `"scsampler_maximin"`, `"geosketch"` or `"random"`.
#' @param refiner Global refinement rule: `"fft"` (default),
#'   `"scsampler_maximin"`, `"geosketch"`, `"maximin"`, `"local_swap"` or
#'   `"none"`.
#' @param seed Random seed.
#' @param certify If `TRUE`, also compute the covering radius and the
#'   a posteriori approximation certificate. This adds a pass over the full
#'   data; leave it `FALSE` when timing.
#' @param keep_block_labels If `TRUE`, keep the block label of every row in
#'   the result (one integer per row of `X`).
#' @param ... Further arguments passed to `pros.sketch()`, such as `alpha`,
#'   `mix`, `mix_source`, `d_intrinsic`, `refine_max_iter` or `verbose`. See
#'   [pros_options()].
#'
#' @return An object of class `pros_sketch`, a list with:
#'   \describe{
#'     \item{indices}{Sorted 1-based row indices of the sketch.}
#'     \item{pool_indices}{1-based row indices of the candidate pool.}
#'     \item{n_blocks, budget}{Realised block count and pool size.}
#'     \item{m_per_block}{Candidate quota of each block.}
#'     \item{timings}{Seconds per stage (`partition`, `stage1`, `stage2`,
#'       `total`).}
#'     \item{config}{The resolved parameter set.}
#'     \item{certificate}{When `certify = TRUE`, the certificate fields
#'       (`radius`, `rho`, `opt_lower`, `opt_upper`, `ratio_upper`, ...).}
#'     \item{block_labels}{When `keep_block_labels = TRUE`, the 1-based block
#'       of each row.}
#'   }
#'
#' @examples
#' \dontrun{
#' X <- matrix(runif(20000 * 10), ncol = 10)
#' res <- pros_sketch(X, n = 500, seed = 1)
#' head(res$indices)
#'
#' # Accelerate the scSampler selection rule
#' res2 <- pros_sketch(X, n = 500, allocator = "proportional",
#'                     selector = "scsampler_maximin",
#'                     refiner = "scsampler_maximin")
#' }
#' @export
pros_sketch <- function(X, n,
                        partitioner = "kmeans",
                        n_blocks = "auto",
                        allocator = "water_filling",
                        r = 10,
                        selector = "fft",
                        refiner = "fft",
                        seed = 0L,
                        certify = FALSE,
                        keep_block_labels = FALSE,
                        ...) {
  X <- .check_matrix(X)
  N <- nrow(X)
  n <- as.integer(n)
  if (length(n) != 1L || is.na(n) || n < 1L || n > N) {
    stop("'n' must be a single integer between 1 and nrow(X) (", N, ").",
         call. = FALSE)
  }
  pros <- .pros_module()
  args <- .to_py_args(c(list(partitioner = partitioner, n_blocks = n_blocks,
                             allocator = allocator, r = r, selector = selector,
                             refiner = refiner, seed = seed,
                             certify = isTRUE(certify)),
                        list(...)))
  res <- tryCatch(
    do.call(pros$sketch, c(list(reticulate::r_to_py(X), n), args)),
    error = function(e) {
      msg <- conditionMessage(e)
      if (grepl("requires a working (scsampler|geosketch)", msg)) {
        stop(msg, "\nThe scSampler and GeoSketch rules need the full ",
             "installation. Restart R and run library(prosr); pros_config() ",
             "(not pros_config_light()), or run prosr::install_pros() and ",
             "restart R.", call. = FALSE)
      }
      stop(e)
    })
  .as_pros_sketch(res, N = N, keep_block_labels = keep_block_labels)
}

.cert_fields <- c("radius", "rho", "opt_lower", "opt_upper", "ratio_upper",
                  "rho_over_opt", "theory_bound", "bound_slack")

.as_pros_sketch <- function(res, N, keep_block_labels = FALSE) {
  # SketchResult is a dict subclass; convert it as a plain dict to get a list.
  r <- reticulate::py_to_r(reticulate::import_builtins(convert = FALSE)$dict(res))
  get <- function(k) if (k %in% names(r)) r[[k]] else NULL
  out <- list(
    indices      = as.integer(get("indices")) + 1L,
    pool_indices = as.integer(get("pool_indices")) + 1L,
    n_blocks     = as.integer(get("n_blocks")),
    budget       = as.integer(get("budget")),
    m_per_block  = as.integer(get("m_per_block")),
    timings      = unlist(get("timings")),
    config       = get("config"),
    N            = as.integer(N)
  )
  cert <- r[intersect(.cert_fields, names(r))]
  if (length(cert)) out$certificate <- lapply(cert, as.numeric)
  if (isTRUE(keep_block_labels) && !is.null(get("block_labels"))) {
    out$block_labels <- as.integer(get("block_labels")) + 1L
  }
  class(out) <- "pros_sketch"
  out
}

#' @export
print.pros_sketch <- function(x, ...) {
  cfg <- x$config
  fmt <- function(k) if (!is.null(cfg[[k]])) format(cfg[[k]]) else "?"
  cat("PROS sketch:", length(x$indices), "of", x$N, "observations\n")
  cat("  partitioner =", fmt("partitioner"), " blocks =", x$n_blocks,
      " allocator =", fmt("allocator"), "\n")
  cat("  r =", fmt("r"), " pool =", x$budget, " selector =", fmt("selector"),
      " refiner =", fmt("refiner"), "\n")
  if (!is.null(x$timings[["total"]])) {
    cat(sprintf("  time: %.2f s\n", x$timings[["total"]]))
  }
  if (!is.null(x$certificate)) {
    cc <- x$certificate
    cat(sprintf("  covering radius = %.4g, certified ratio <= %.3g\n",
                cc$radius, cc$ratio_upper))
  }
  invisible(x)
}

#' Covering radius of a subset of rows
#'
#' Largest distance from any row of `X` to its nearest selected row: the
#' worst-case coverage of a sketch (lower is better). Useful for comparing
#' sketches from different methods in the same coordinate space.
#'
#' @param X Numeric matrix, observations in rows.
#' @param idx 1-based row indices of the subset.
#' @return A single number.
#' @examples
#' \dontrun{
#' X <- matrix(runif(5000 * 5), ncol = 5)
#' pros_covering_radius(X, pros_sketch(X, 100)$indices)
#' }
#' @export
pros_covering_radius <- function(X, idx) {
  X <- .check_matrix(X)
  idx <- as.integer(idx)
  if (!length(idx) || anyNA(idx) || any(idx < 1L | idx > nrow(X))) {
    stop("'idx' must be valid 1-based row indices of 'X'.", call. = FALSE)
  }
  .pros_module()
  geom <- reticulate::import("pros.geometry", delay_load = FALSE)
  centres <- X[unique(idx), , drop = FALSE]
  as.numeric(geom$covering_radius(reticulate::r_to_py(X),
                                  reticulate::r_to_py(centres)))
}
