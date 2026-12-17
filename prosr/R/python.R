.pros_env <- new.env(parent = emptyenv())

# Optional dependencies of pros-sketch for the scSampler and GeoSketch rules,
# as declared by the Python package itself (its "scsampler" and "geosketch"
# extras also bring in scanpy and the other packages that scsampler imports).
.extras_tag <- "[scsampler,geosketch]"

# scsampler 1.0.2 fails with NumPy >= 2.4 (an array assigned to a single
# element in uclab()). Keep NumPy below 2.4 when the extras are requested,
# until a fixed scsampler is released.
.extras_constraints <- "numpy<2.4"

.pros_spec <- function(extras = FALSE, version = NULL) {
  spec <- paste0("pros-sketch", if (isTRUE(extras)) .extras_tag,
                 if (!is.null(version)) paste0("==", version))
  if (isTRUE(extras)) spec <- c(spec, .extras_constraints)
  spec
}

#' Install the PROS Python package into a dedicated environment
#'
#' Most users do not need this function: with reticulate 1.41 or later,
#' prosr declares its Python requirement when loaded and reticulate installs
#' `pros-sketch` automatically the first time it is used. Use
#' `install_pros()` with an older reticulate, or to keep a fixed,
#' reusable environment.
#'
#' By default `pros-sketch` is installed into a Python environment named
#' `"r-pros"`, created if needed. prosr uses that environment automatically in
#' later R sessions, unless another Python has been chosen first (for example
#' with `RETICULATE_PYTHON`).
#'
#' @param envname Name of the environment to install into.
#' @param method Installation method passed to [reticulate::py_install()]:
#'   `"auto"`, `"virtualenv"` or `"conda"`.
#' @param version Optional version string, for example `"0.1.3"`.
#' @param extras If `TRUE`, install `pros-sketch[scsampler,geosketch]`: the
#'   package's own optional dependencies for the `"scsampler_maximin"` and
#'   `"geosketch"` selectors and refiners (the upstream `scsampler` and
#'   `geosketch` packages, and `scanpy`, which `scsampler` needs). NumPy is
#'   kept below 2.4, which the current `scsampler` release needs.
#' @param ... Further arguments passed to [reticulate::py_install()].
#' @return Invisibly, the result of [reticulate::py_install()].
#' @seealso [pros_require_extras()], [pros_config()]
#' @examples
#' \dontrun{
#' install_pros()
#' install_pros(extras = TRUE)  # to use scSampler or GeoSketch rules
#' }
#' @export
install_pros <- function(envname = "r-pros", method = "auto", version = NULL,
                         extras = FALSE, ...) {
  pkg <- .pros_spec(extras = extras, version = version)
  out <- reticulate::py_install(pkg, envname = envname, method = method,
                                pip = TRUE, ...)
  message("Installed into the Python environment '", envname, "'.\n",
          "Restart R; prosr will then use this environment automatically.")
  invisible(out)
}

#' Request the scSampler and GeoSketch selection rules
#'
#' The `"scsampler_maximin"` and `"geosketch"` selectors and refiners call
#' the upstream Python packages. With reticulate 1.41 or later, call this
#' function at the start of an R session, before any sketching, and reticulate
#' will provide them automatically. With an older reticulate, use
#' `install_pros(extras = TRUE)` instead.
#'
#' @return Invisibly `TRUE` if the request was registered, otherwise `FALSE`.
#' @examples
#' \dontrun{
#' library(prosr)
#' pros_require_extras()
#' SketchPROS(obj, 5000, allocator = "proportional",
#'            selector = "scsampler_maximin", refiner = "scsampler_maximin")
#' }
#' @export
pros_require_extras <- function() {
  if (!.has_py_require()) {
    message("Your reticulate is older than 1.41. Run ",
            "prosr::install_pros(extras = TRUE) and restart R instead.")
    return(invisible(FALSE))
  }
  if (isTRUE(reticulate::py_available(initialize = FALSE))) {
    message("Python is already running in this R session, so new packages ",
            "cannot be added to it. Restart R and call ",
            "prosr::pros_require_extras() before sketching.")
    return(invisible(FALSE))
  }
  .py_require(.pros_spec(extras = TRUE))
  invisible(TRUE)
}

#' Check whether the PROS Python package can be loaded
#'
#' @return `TRUE` if the Python module `pros` is importable from the Python
#'   environment that 'reticulate' uses, otherwise `FALSE`. Calling it starts
#'   Python in the R session if it is not running yet.
#' @examples
#' \dontrun{
#' pros_available()
#' }
#' @export
pros_available <- function() {
  isTRUE(tryCatch(reticulate::py_module_available("pros"),
                  error = function(e) FALSE))
}

#' Show which Python environment prosr uses
#'
#' Prints the Python executable that reticulate has selected, and whether
#' `pros-sketch` and the optional upstream packages can be loaded from it.
#'
#' @return Invisibly, a list with `python`, `pros_version` and `extras`
#'   (a logical vector).
#' @export
pros_config <- function() {
  cfg <- reticulate::py_config()
  has <- function(m) isTRUE(tryCatch(reticulate::py_module_available(m),
                                     error = function(e) FALSE))
  ver <- if (has("pros")) pros_version() else NA_character_
  ext <- vapply(c(scsampler = "scsampler", geosketch = "geosketch"), has,
                logical(1))
  cat("Python:       ", cfg$python, "\n")
  cat("pros-sketch:  ", if (is.na(ver)) "not found" else ver, "\n")
  cat("scsampler:    ", if (ext[["scsampler"]]) "available" else "not found", "\n")
  cat("geosketch:    ", if (ext[["geosketch"]]) "available" else "not found", "\n")
  invisible(list(python = cfg$python, pros_version = ver, extras = ext))
}

#' Version of the PROS Python package in use
#'
#' @return A character string, such as `"0.1.3"`.
#' @export
pros_version <- function() {
  as.character(.pros_module()$`__version__`)
}

.pros_module <- function() {
  if (is.null(.pros_env$module)) {
    if (!pros_available()) {
      py <- tryCatch(reticulate::py_config()$python, error = function(e) NA)
      stop("The Python package 'pros-sketch' was not found in the Python ",
           "environment that reticulate is using",
           if (!is.na(py)) paste0(" (", py, ")"), ".\n",
           "To fix this, run prosr::install_pros(), restart R and try again.\n",
           "If you chose this Python yourself (RETICULATE_PYTHON, ",
           "use_virtualenv() or use_condaenv()), install pros-sketch into it ",
           "with pip.", call. = FALSE)
    }
    .pros_env$module <- reticulate::import("pros", delay_load = FALSE)
  }
  .pros_env$module
}

#' Print the options accepted by PROS
#'
#' Prints the partitioners, allocators, selectors and refiners that
#' [pros_sketch()] and [SketchPROS()] accept, with a short description of each.
#'
#' @param category Optional option family, one of `"partitioner"`,
#'   `"n_blocks"`, `"allocator"`, `"selector"`, `"refiner"` or `"mix_source"`.
#' @return Invisibly `NULL`; called for its printed output.
#' @examples
#' \dontrun{
#' pros_options("refiner")
#' }
#' @export
pros_options <- function(category = NULL) {
  out <- reticulate::py_capture_output(.pros_module()$options(category))
  cat(out)
  invisible(NULL)
}
