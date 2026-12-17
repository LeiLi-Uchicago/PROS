# Installation

PROS is one Python package, published on PyPI as **`pros-sketch`** and
imported as **`pros`**. R and Seurat users call the same package through the
**`prosr`** wrapper, so results are identical in both languages.

=== "Python"

    PROS needs Python 3.10 or later. The core package depends only on NumPy,
    SciPy and scikit-learn.

    ```bash
    pip install pros-sketch
    ```

    Check that it works:

    ```bash
    python -c "import pros; print(pros.__version__)"
    ```

    !!! tip "Use a fresh environment"
        If you are unsure which Python `pip` installs into, create a separate
        environment first, for example
        `python -m venv pros-env && source pros-env/bin/activate`
        (on Windows: `pros-env\Scripts\activate`), or
        `conda create -n pros python=3.12 && conda activate pros`.

=== "R / Seurat"

    ```r
    install.packages(c("reticulate", "remotes"))
    remotes::install_github("LeiLi-Uchicago/PROS", subdir = "prosr")

    library(prosr)
    pros_config()
    ```

    With reticulate 1.41 or later, there is no Python setup to do: the first
    `pros_config()` downloads Python and the packages into a cached
    environment (a few minutes, once), and later sessions reuse it.
    See [R and Seurat](r-seurat.md#installation) for the light installation,
    older reticulate versions and choosing your own Python.

## Optional extras (Python)

The core package covers everything except AnnData input and the two rules
that call other packages. Add what you need in square brackets:

| Extra | Adds | Needed for |
|---|---|---|
| `adata` | `anndata` | [`pros.sketch_adata()`](api.md#prossketch_adata) |
| `scanpy` | `anndata`, `scanpy` | Scanpy workflows, as in the [Quickstart](quickstart.md#anndata-and-scanpy) |
| `scsampler` | `scsampler`, `scanpy`, and keeps NumPy below 2.4 | `selector` or `refiner="scsampler_maximin"` |
| `geosketch` | `geosketch` | `selector` or `refiner="geosketch"` |
| `all` | all of the above, plus test and docs tools | development |

For example, a typical single-cell setup with every selection rule:

```bash
pip install "pros-sketch[adata,scsampler,geosketch]" "numpy<2.4"
```

!!! warning "scSampler and NumPy 2.4"
    The current scSampler release (1.0.2) fails with NumPy 2.4 or later, so
    keep NumPy below 2.4 when you use the scSampler rules (the `scsampler`
    extra does this for you). A fix has been proposed upstream. The default
    rules and GeoSketch are not affected.

## Installing from source

To use the latest code from GitHub, or to work on PROS itself:

```bash
git clone https://github.com/LeiLi-Uchicago/PROS.git
cd PROS
python -m pip install -e ".[dev]"     # editable install with test tools
python -m pytest                      # run the tests
```

To build this documentation locally:

```bash
python -m pip install -e ".[docs]"
mkdocs serve
```

## Next steps

- [Quickstart (Python)](quickstart.md): your first sketch.
- [R and Seurat](r-seurat.md): `SketchPROS()` on a Seurat object.
- [FAQ and troubleshooting](faq.md) if something does not work.
