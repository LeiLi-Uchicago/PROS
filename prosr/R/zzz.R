.pros_envname <- "r-pros"

.has_py_require <- function() {
  exists("py_require", envir = asNamespace("reticulate"), inherits = FALSE)
}

.env_exists <- function(envname) {
  venv <- isTRUE(tryCatch(reticulate::virtualenv_exists(envname),
                          error = function(e) FALSE))
  conda <- !venv && isTRUE(tryCatch(reticulate::condaenv_exists(envname),
                                    error = function(e) FALSE))
  c(virtualenv = venv, conda = conda)
}

.onLoad <- function(libname, pkgname) {
  # Respect an explicit choice of Python by the user.
  if (nzchar(Sys.getenv("RETICULATE_PYTHON"))) return(invisible())
  if (isTRUE(reticulate::py_available(initialize = FALSE))) return(invisible())

  # 1. A dedicated environment made by install_pros() takes precedence.
  ex <- .env_exists(.pros_envname)
  if (ex[["virtualenv"]]) {
    try(reticulate::use_virtualenv(.pros_envname, required = FALSE),
        silent = TRUE)
  } else if (ex[["conda"]]) {
    try(reticulate::use_condaenv(.pros_envname, required = FALSE),
        silent = TRUE)
  }

  # 2. With reticulate >= 1.41, declare the requirement so that reticulate
  #    can provide pros-sketch automatically in an ephemeral environment:
  #    the full installation (with the scsampler and geosketch extras) by
  #    default, or the light one if options(prosr.light = TRUE) or
  #    PROSR_LIGHT=true was set. pros_config_light() can still switch to
  #    the light installation before Python starts.
  if (.has_py_require()) {
    try(.py_require(.pros_spec(extras = !.light_requested())), silent = TRUE)
  }
  invisible()
}

# py_require() exists only in reticulate >= 1.41; look it up at run time so
# that prosr still installs and loads with older versions.
.py_require <- function(...) {
  getExportedValue("reticulate", "py_require")(...)
}
