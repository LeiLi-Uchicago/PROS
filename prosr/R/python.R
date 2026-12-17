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
#' `pros-sketch` automatically the first time it is used (see [pros_config()]).
#' Use `install_pros()` with an older reticulate, or to keep a fixed,
#' reusable environment.
#'
#' By default the full installation is made: `pros-sketch` with its
#' `scsampler` and `geosketch` extras, in a Python environment named
#' `"r-pros"`, created if needed. prosr uses that environment automatically in
#' later R sessions, unless another Python has been chosen first (for example
#' with `RETICULATE_PYTHON`).
#'
#' @param envname Name of the environment to install into.
#' @param method Installation method passed to [reticulate::py_install()]:
#'   `"auto"`, `"virtualenv"` or `"conda"`.
#' @param version Optional version string, for example `"0.1.3"`.
#' @param extras If `TRUE` (the default), install
#'   `pros-sketch[scsampler,geosketch]`: the package's own optional
#'   dependencies for the `"scsampler_maximin"` and `"geosketch"` selectors
#'   and refiners (the upstream `scsampler` and `geosketch` packages, and
#'   `scanpy`, which `scsampler` needs), with NumPy kept below 2.4, which the
#'   current `scsampler` release needs. Use `extras = FALSE` for the light
#'   installation (NumPy, SciPy and scikit-learn only).
#' @param ... Further arguments passed to [reticulate::py_install()].
#' @return Invisibly, the result of [reticulate::py_install()].
#' @seealso [pros_config()], [pros_config_light()]
#' @examples
#' \dontrun{
#' install_pros()                 # full installation
#' install_pros(extras = FALSE)   # light installation
#' }
#' @export
install_pros <- function(envname = "r-pros", method = "auto", version = NULL,
                         extras = TRUE, ...) {
  pkg <- .pros_spec(extras = extras, version = version)
  out <- reticulate::py_install(pkg, envname = envname, method = method,
                                pip = TRUE, ...)
  message("Installed into the Python environment '", envname, "'.\n",
          "Restart R; prosr will then use this environment automatically.")
  invisible(out)
}

# The light installation is chosen with pros_config_light(), or before
# library(prosr) with options(prosr.light = TRUE) or PROSR_LIGHT=true.
.light_requested <- function() {
  isTRUE(getOption("prosr.light")) ||
    tolower(Sys.getenv("PROSR_LIGHT")) %in% c("1", "true", "yes")
}

#' Set up and check the Python environment that prosr uses
#'
#' With reticulate 1.41 or later, prosr asks reticulate for the **full
#' installation** when it is loaded: `pros-sketch` with the optional
#' `scsampler` and `geosketch` packages (and `scanpy`, which `scsampler`
#' needs), with NumPy kept below 2.4. reticulate downloads them into a cached
#' environment the first time Python starts in an R session: this takes a few
#' minutes once, and later sessions reuse the cache.
#'
#' `pros_config()` starts Python (installing it if needed) and prints the
#' Python executable in use and whether `pros-sketch` and the optional
#' packages can be loaded from it.
#'
#' `pros_config_light()` does the same with the **light installation**:
#' `pros-sketch` with only NumPy, SciPy and scikit-learn. It is quicker to
#' install, and all default settings of PROS work with it; only the
#' `"scsampler_maximin"` and `"geosketch"` selectors and refiners need the
#' full installation. Call it right after `library(prosr)`, before anything
#' else starts Python in the R session. To choose the light installation
#' every time, set `options(prosr.light = TRUE)` (for example in
#' `.Rprofile`), or the environment variable `PROSR_LIGHT=true`, before
#' `library(prosr)`.
#'
#' A Python that you chose yourself (`RETICULATE_PYTHON`,
#' `reticulate::use_virtualenv()` or `use_condaenv()`), or the `r-pros`
#' environment made by [install_pros()], is used as it is: these functions
#' then only report on it.
#'
#' @return Invisibly, a list with `python`, `pros_version` and `extras`
#'   (a logical vector).
#' @seealso [install_pros()]
#' @examples
#' \dontrun{
#' library(prosr)
#' pros_config()          # full installation (default)
#'
#' # or, in a new R session:
#' library(prosr)
#' pros_config_light()    # light installation
#' }
#' @export
pros_config <- function() {
  .pros_report()
}

#' @rdname pros_config
#' @export
pros_config_light <- function() {
  if (isTRUE(reticulate::py_available(initialize = FALSE))) {
    message("Python is already running in this R session, so the ",
            "installation can no longer be changed. For the light ",
            "installation, restart R and call prosr::pros_config_light() ",
            "right after library(prosr).")
  } else if (.has_py_require()) {
    try(.py_require(.pros_spec(extras = TRUE), action = "remove"),
        silent = TRUE)
    .py_require(.pros_spec(extras = FALSE))
  }
  .pros_report()
}

.pros_report <- function() {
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
  if (!is.na(ver) && !all(ext)) {
    cat("\nscsampler and geosketch are optional: they are needed only for the",
        "\n\"scsampler_maximin\" and \"geosketch\" selectors and refiners.",
        "\nTo add them, restart R and run library(prosr); pros_config()",
        "\n(or prosr::install_pros(), then restart R).\n")
  }
  invisible(list(python = cfg$python, pros_version = ver, extras = ext))
}

#' Request the scSampler and GeoSketch selection rules
#'
#' Rarely needed: [pros_config()] and plain `library(prosr)` already request
#' the full installation, which includes them. Use this after choosing the
#' light installation with `options(prosr.light = TRUE)` or `PROSR_LIGHT`,
#' to add them for one session. Call it before anything starts Python.
#' With an older reticulate, use [install_pros()] instead.
#'
#' @return Invisibly `TRUE` if the request was registered, otherwise `FALSE`.
#' @examples
#' \dontrun{
#' options(prosr.light = TRUE)
#' library(prosr)
#' pros_require_extras()
#' }
#' @export
pros_require_extras <- function() {
  if (!.has_py_require()) {
    message("Your reticulate is older than 1.41. Run ",
            "prosr::install_pros() and restart R instead.")
    return(invisible(FALSE))
  }
  if (isTRUE(reticulate::py_available(initialize = FALSE))) {
    message("Python is already running in this R session, so new packages ",
            "cannot be added to it. Restart R and run library(prosr); ",
            "pros_config().")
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
