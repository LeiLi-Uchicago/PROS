skip_if_no_pros <- function() {
  skip_if_not(pros_available(), "Python package 'pros-sketch' not available")
}

make_data <- function(N = 3000, d = 8, seed = 1) {
  set.seed(seed)
  centres <- matrix(rnorm(6 * d, sd = 5), ncol = d)
  lab <- sample(6, N, replace = TRUE, prob = c(.4, .3, .15, .1, .04, .01))
  X <- centres[lab, ] + matrix(rnorm(N * d), ncol = d)
  rownames(X) <- paste0("cell", seq_len(N))
  colnames(X) <- paste0("PC_", seq_len(d))
  X
}

test_that("pros_sketch returns n unique, sorted, 1-based indices", {
  skip_if_no_pros()
  X <- make_data()
  res <- pros_sketch(X, n = 200, seed = 1)
  expect_s3_class(res, "pros_sketch")
  expect_length(res$indices, 200)
  expect_false(anyDuplicated(res$indices) > 0)
  expect_true(all(res$indices >= 1 & res$indices <= nrow(X)))
  expect_false(is.unsorted(res$indices))
  expect_true(all(res$indices %in% res$pool_indices))
  expect_true(all(c("partition", "stage1", "stage2", "total") %in%
                    names(res$timings)))
})

test_that("results match the Python package exactly", {
  skip_if_no_pros()
  X <- make_data()
  py <- reticulate::import("pros")
  np <- reticulate::import("numpy", convert = FALSE)
  ref <- py$sketch(np$asarray(X), 150L, seed = 3L, n_blocks = 16L, r = 5)
  ref_idx <- as.integer(ref[["indices"]]) + 1L
  res <- pros_sketch(X, n = 150, seed = 3, n_blocks = 16, r = 5)
  expect_identical(res$indices, ref_idx)
})

test_that("the same seed gives the same sketch", {
  skip_if_no_pros()
  X <- make_data()
  a <- pros_sketch(X, n = 100, seed = 7)
  b <- pros_sketch(X, n = 100, seed = 7)
  expect_identical(a$indices, b$indices)
})

test_that("certify adds a certificate that agrees with pros_covering_radius", {
  skip_if_no_pros()
  X <- make_data()
  res <- pros_sketch(X, n = 100, certify = TRUE)
  expect_true(all(c("radius", "ratio_upper") %in% names(res$certificate)))
  expect_gte(res$certificate$ratio_upper, 1)
  expect_equal(pros_covering_radius(X, res$indices), res$certificate$radius,
               tolerance = 1e-8)
})

test_that("PROS covers the data better than a uniform sample", {
  skip_if_no_pros()
  X <- make_data()
  set.seed(2)
  r_unif <- pros_covering_radius(X, sample(nrow(X), 100))
  r_pros <- pros_covering_radius(X, pros_sketch(X, n = 100)$indices)
  expect_lt(r_pros, r_unif)
})

test_that("invalid input is rejected", {
  skip_if_no_pros()
  X <- make_data(N = 200)
  expect_error(pros_sketch(X, n = 0), "between 1 and")
  expect_error(pros_sketch(X, n = 201), "between 1 and")
  X[1, 1] <- NA
  expect_error(pros_sketch(X, n = 10), "non-finite")
  expect_error(pros_sketch(letters, n = 2), "numeric matrix")
})

test_that("SketchPROS works on a Seurat object", {
  skip_if_no_pros()
  skip_if_not_installed("SeuratObject")
  X <- make_data(N = 1500, d = 10)
  counts <- Matrix::Matrix(matrix(rpois(50 * nrow(X), 1), nrow = 50,
                                  dimnames = list(paste0("g", 1:50),
                                                  rownames(X))),
                           sparse = TRUE)
  obj <- SeuratObject::CreateSeuratObject(counts = counts)
  obj[["pca"]] <- SeuratObject::CreateDimReducObject(
    embeddings = X, key = "PC_", assay = "RNA")

  cells <- SketchPROS(obj, ncells = 100, output = "cells", seed = 1)
  expect_length(cells, 100)
  expect_true(all(cells %in% colnames(obj)))
  # identical to sketching the embedding directly
  expect_identical(cells, rownames(X)[pros_sketch(X, 100, seed = 1)$indices])

  sub <- SketchPROS(obj, ncells = 100, seed = 1)
  expect_setequal(colnames(sub), cells)
  expect_false(is.null(SeuratObject::Misc(sub, "pros_sketch")))

  full <- SketchPROS(obj, ncells = 100, output = "object", seed = 1)
  expect_equal(ncol(full), ncol(obj))
  expect_equal(sum(full$pros_sketch), 100)

  expect_equal(CoveringRadius(obj, cells),
               pros_covering_radius(X, match(cells, rownames(X))))
  expect_error(SketchPROS(obj, 10, reduction = "umap"), "not found")
  expect_error(SketchPROS(obj, 10, dims = 1:20), "within")
})

test_that("pros_config reports the Python in use", {
  skip_if_no_pros()
  cfg <- suppressMessages(capture.output(out <- pros_config()))
  expect_true(any(grepl("pros-sketch", cfg)))
  expect_identical(out$pros_version, pros_version())
})

test_that("the full installation is the default and light can be chosen", {
  expect_identical(prosr:::.pros_spec(extras = TRUE),
                   c("pros-sketch[scsampler,geosketch]", "numpy<2.4"))
  expect_identical(prosr:::.pros_spec(extras = FALSE), "pros-sketch")
  expect_identical(formals(install_pros)$extras, TRUE)
  withr::local_options(prosr.light = NULL)
  withr::local_envvar(PROSR_LIGHT = "")
  expect_false(prosr:::.light_requested())
  withr::local_options(prosr.light = TRUE)
  expect_true(prosr:::.light_requested())
  withr::local_options(prosr.light = NULL)
  withr::local_envvar(PROSR_LIGHT = "true")
  expect_true(prosr:::.light_requested())
})

test_that("pros_config_light explains that a running Python cannot change", {
  skip_if_no_pros()
  expect_message(capture.output(out <- pros_config_light()),
                 "already running")
  expect_identical(out$pros_version, pros_version())
})
