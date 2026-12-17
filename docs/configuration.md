# Choosing settings

**Short version: the defaults are a good starting point.** For most uses you
only choose the sketch size `n` and, for reproducibility, a `seed`:

```python
res = pros.sketch(X, n=5_000, seed=0)
```

This page explains what the other settings do, when to change them, and how
to reproduce existing methods with them. Every option can also be listed from
Python with `pros.options()`, or from R with `pros_options()`.

## The pipeline at a glance

PROS runs in three stages, and each has a setting that chooses how it is
done:

| Stage | Argument | Default | What it decides |
|---|---|---|---|
| Partition | `partitioner`, `n_blocks` | `"kmeans"`, `"auto"` | how the data are split into blocks |
| Allocate | `allocator` | `"water_filling"` | how many candidates each block may contribute |
| Oversample | `r` | `10.0` | how large the candidate pool is: `r × n` rows |
| Select locally | `selector` | `"fft"` | which candidates are picked inside each block |
| Refine globally | `refiner` | `"fft"` | which `n` rows of the pool form the sketch |
| Keep proportions | `mix`, `mix_source` | `0.0`, `"pool"` | a share of the sketch drawn uniformly at random |

```python
pros.sketch(
    X, n=1_000,
    partitioner="kmeans", n_blocks="auto",
    allocator="water_filling", r=10.0,
    selector="fft", refiner="fft",
    mix=0.0, seed=0,
)
```

## How big should the sketch be?

`n` is the number of rows you keep, and the only argument without a default.
There is no universal value: use the size that your downstream analysis can
afford. A larger sketch covers the data more finely, with diminishing
returns. To see how the coverage changes with `n` on your data, compare the
covering radius of a few sizes (see [Evaluating a sketch](evaluation.md)):

```python
for n in (1_000, 2_000, 5_000, 10_000):
    res = pros.sketch(X, n=n, seed=0, certify=True)
    print(n, round(res.radius, 3))
```

## Two numbers describe the method: B and r

The number of blocks `B` (`n_blocks`) and the oversampling ratio `r` describe
*how* a selection rule is executed. Existing methods sit at the edges of this
space, and PROS fills in the interior:

| | `r = 1` (local choices are final) | `r > 1` (local choices are candidates) |
|---|---|---|
| **`B = 1`** (no partition) | one global selection, as in farthest-first traversal or global scSampler: best coverage, slowest | brings no speed-up: stage 1 already looks at all the data |
| **`B > 1`** | blockwise selection, as in blocked scSampler or TreeHopper: fast, but blocks never compete | **PROS**: fast, and global refinement lets blocks compete |

You can run the edge cases with the same function, which is convenient for
comparisons:

```python
# Global farthest-first traversal (B = 1, r = 1)
pros.sketch(X, n, partitioner="none", r=1, refiner="none")

# Blockwise farthest-first traversal (B > 1, r = 1)
pros.sketch(X, n, r=1, refiner="none")

# PROS (B > 1, r > 1): the defaults
pros.sketch(X, n)
```

With `r = 1` the pool already has exactly `n` rows, and `refiner="none"`
keeps all of them.

### The oversampling ratio `r`

`r` is the main accuracy dial. The candidate pool holds `min(r × n, N)` rows,
and the final selection is made among them. A larger `r` offers more
alternatives, which usually brings the sketch closer to a global selection,
at the cost of a larger pool to refine. The default `r = 10` is a
balanced starting point. The improvement is not guaranteed to be
monotonic in `r`; [`pros.choose_r()`](evaluation.md#choosing-r-automatically)
picks a value from a grid for you.

### The number of blocks `n_blocks`

`"auto"` (the default) uses the empirical rule `round(0.0924 × N^0.62)`,
clipped to between 8 and 1,024 blocks, for example:

| Rows `N` | 10,000 | 100,000 | 1,000,000 | 10,000,000 |
|---|---|---|---|---|
| Blocks | 28 | 116 | 485 | 1,024 |

More blocks make stage 1 cheaper but each block sees less of the data. Pass
an integer to set it yourself. The value actually used is in `res.n_blocks`.

## The modules

### Partitioner

| Value | Description | When to use |
|---|---|---|
| `"kmeans"` (default) | MiniBatchKMeans clusters as blocks | general use; blocks follow the data's structure |
| `"pc_tree"` | recursive median splits along the leading principal component; blocks of similar size | an alternative to k-means that involves no randomness |
| `"random"` | equal-size random blocks | baselines, and controlled comparisons of selection rules |
| `"none"` | one block holding all the data | global methods (`B = 1`) |

### Allocator

The allocator divides the pool budget `r × n` among blocks.

| Value | Description |
|---|---|
| `"water_filling"` (default) | geometry-aware: repeatedly gives the next candidate to whichever block is currently worst covered, so no block is left coarse. It is fused with farthest-first selection, so it **requires `selector="fft"`** |
| `"proportional"` | proportional to block size |
| `"power"` | proportional to block size raised to `alpha` (default `0.5`), which favours small blocks more than `"proportional"` |
| `"volume"` | follows each block's estimated volume; uses the intrinsic dimension `d_intrinsic` (set it; it defaults to 5 with a warning) |
| `"uniform"` | as even across blocks as their sizes allow |

To use any selector other than `"fft"`, choose an allocator other than
`"water_filling"`.

### Selector (stage 1, inside each block)

| Value | Description |
|---|---|
| `"fft"` (default) | farthest-first traversal: each new point is the one farthest from those already chosen |
| `"scsampler_maximin"` | the upstream scSampler package's maximin selection (needs the `scsampler` extra) |
| `"geosketch"` | the upstream GeoSketch package (needs the `geosketch` extra) |
| `"random"` | uniform sampling without replacement |

### Refiner (stage 2, over the pool)

| Value | Description |
|---|---|
| `"fft"` (default) | farthest-first traversal over the pool; targets worst-case coverage |
| `"scsampler_maximin"` | upstream scSampler, run once on the whole pool |
| `"geosketch"` | upstream GeoSketch on the pool; covers the data's volume evenly; requires `mix=0` |
| `"maximin"` | a PROS swap heuristic, started from FFT, that increases the separation between selected points |
| `"local_swap"` | a swap-based local search that tries to lower the covering radius further |
| `"none"` | uniformly downsamples the pool to `n` rows |

The final selection rule keeps its own character inside PROS, so choose it
for your goal: worst-case coverage (`"fft"`), separation between selected
points (`"scsampler_maximin"`, `"maximin"`), or even coverage of the data's
volume (`"geosketch"`). `refine_max_iter` (default 25) caps the number of
passes of the two swap heuristics.

### Keeping proportions: `mix`

A geometric sketch deliberately over-represents rare regions and
under-represents abundant ones. If you also need abundant populations to
keep roughly their share, reserve a fraction `mix` of the sketch for a
uniform random sample:

```python
res = pros.sketch(X, n=5_000, mix=0.2, seed=0)   # 20% uniform, 80% geometric
```

`mix_source="pool"` (default) draws the uniform part from the candidate
pool; `mix_source="data"` draws it from the full data. `mix > 0` requires
`refiner="fft"`. The trade-off is a somewhat larger covering radius.

## Recipes

| Goal | Settings |
|---|---|
| Good general-purpose sketch | defaults |
| Closer to a global selection, more time | `r=20` |
| Faster, coarser | `r=5` |
| Accelerated scSampler | `allocator="proportional", selector="scsampler_maximin", refiner="scsampler_maximin"` |
| GeoSketch-style volume coverage | `allocator="power", refiner="geosketch"` |
| Keep abundant populations represented | `mix=0.2` (or another fraction) |
| Global scSampler, for comparison | `partitioner="none", allocator="uniform", r=1, selector="scsampler_maximin", refiner="none"` |
| Blockwise scSampler, for comparison | `allocator="proportional", r=1, selector="scsampler_maximin", refiner="none"` |

## Rules that are checked

PROS raises an error instead of silently changing your settings when a
combination is not supported:

- `allocator="water_filling"` requires `selector="fft"`.
- `mix > 0` requires `refiner="fft"`.
- `r` must be at least 1, `n` must be between 1 and the number of rows, and
  `mix` between 0 and 1.
- If scSampler or GeoSketch is missing or fails, the error is reported; PROS
  never substitutes another algorithm.

## Input data

PROS uses Euclidean distances on `X` exactly as given; it does not rescale
features. Use a space where Euclidean distance is meaningful:

- **Single-cell data:** a reduced embedding such as 30–50 principal
  components, or a batch-corrected embedding (Harmony, scVI). Not raw or
  normalised counts.
- **Other matrices:** put features on comparable scales first (for example
  min-max scaling to `[0, 1]`), otherwise features with large ranges dominate
  the distances.

## Advanced notes

??? note "Details of the scSampler and GeoSketch adapters"

    `scsampler_maximin` calls the upstream `scsampler.scsampler` function
    with `random_split=1`. As a selector it runs separately within each
    block; as a refiner it runs once on the pooled candidates, and its
    selections are mapped back to rows of `X`. Each call draws a
    reproducible upstream seed from the PROS random generator and restores
    NumPy's legacy random state afterwards. `maximin` is a separate PROS
    heuristic and does not call scSampler.

    `geosketch` calls `geosketch.gs` within each funded block (as a
    selector) or on the ordered candidate pool (as a refiner). Both sample
    rows without replacement; a full quota returns every row, and if all
    coordinates in a block or pool are identical its single box is sampled
    uniformly by row index. For refinement, an integer seed in the upstream
    range (0 to 2³² − 1) is passed through directly; other seeds give a
    reproducible 32-bit seed from the PROS generator. The adapter restores
    NumPy's legacy random state.

    scSampler 1.0.2 imports Scanpy without declaring it as a dependency; the
    `scsampler` extra installs it. scSampler 1.0.2 also fails with NumPy 2.4
    or later; the extra keeps NumPy below 2.4. If you need a newer NumPy,
    a one-line patch in `scsampler/uclab.py` fixes it (see the
    [FAQ](faq.md#scsampler-fails-with-numpy-24-or-later)); record any patch
    with your environment.

??? note "Comparing selection rules fairly"

    To compare FFT and scSampler at both stages, hold partitioning,
    allocation, sketch size, oversampling ratio and seed fixed.
    Water-filling cannot be used here, because it requires FFT selection:

    ```python
    from itertools import product
    import pros

    results = {}
    for selector, refiner in product(("fft", "scsampler_maximin"), repeat=2):
        results[selector, refiner] = pros.sketch(
            X, n=1_000, partitioner="random", n_blocks=32,
            allocator="proportional", r=10,
            selector=selector, refiner=refiner, seed=0,
        )
    ```

    For a fixed selector and seed, both refiners receive the same candidate
    pool. `examples/05_compare_optimizers.py` runs all four combinations over
    several seeds and writes covering radii and timings to a CSV file (see
    [Examples](examples.md)).

??? note "Other details"

    - The pool budget is `min(ceil(r × n), N)`. With `mix_source="data"`,
      reserve points may enlarge the pool beyond this budget; `m_per_block`
      still describes stage 1.
    - `block_radii` and `rho_blockwise_max` are reported only with
      water-filling. An unfunded, nonempty block has an infinite local
      covering radius.
    - Fixed seeds are reproducible within a fixed numerical and software
      environment; for experiments, record dependency versions and thread
      settings.
