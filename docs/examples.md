# Examples

The [`examples/`](https://github.com/LeiLi-Uchicago/PROS/tree/main/examples)
folder of the repository holds short, runnable scripts. They use a small
synthetic dataset in `data/` (or random data if it is missing), so each runs
in seconds.

To run them, get the repository and install PROS, then run a script from the
repository root:

```bash
git clone https://github.com/LeiLi-Uchicago/PROS.git
cd PROS
pip install pros-sketch            # or: python -m pip install -e .
python examples/01_basic_numpy.py
```

| Script | What it shows | Needs |
|---|---|---|
| `01_basic_numpy.py` | sketch a NumPy matrix; pool size and stage timings | core package |
| `02_ann_data.py` | sketch an AnnData object on its `X_pca` embedding and subset it | `adata` extra |
| `03_certification.py` | `certify=True`: radius, pool radius, lower bound and `ratio_upper` | core package |
| `04_compare_configs.py` | compare partitioners and allocators by covering radius and certified ratio | core package |
| `05_compare_optimizers.py` | FFT and scSampler at both stages, over several seeds, written to CSV | `scsampler` extra |

The first four scripts use `partitioner="pc_tree"` (or vary it) on the small
dataset, which needs no randomness for the partition.

## Comparing selection rules on your own data

`05_compare_optimizers.py` runs all four combinations of FFT and scSampler as
`selector` and `refiner`, with random partitioning and proportional
allocation held fixed, and writes the full-data covering radius, the
candidate-pool radius, the sampling wall time, stage timings and dependency
versions to a CSV file:

```bash
# On the bundled synthetic data
python examples/05_compare_optimizers.py --output optimizer_comparison.csv

# On your own coordinates (.npy, or .npz with --key)
python examples/05_compare_optimizers.py --data coordinates.npy \
    --n 1000 --r 10 --n-blocks 32 --seeds 0 1 2 --output comparison.csv
```

The script fixes all numerical libraries to one thread, warms up both rules
before timing, varies the run order by seed, and leaves metric evaluation
out of the timed `wall_s`. On large datasets, the full-data radius can take
a while to evaluate.

## More examples on the project page

The [project home page](https://leili-uchicago.github.io/PROS/#start)
has copy-and-paste quick starts for Python, AnnData and R/Seurat.
