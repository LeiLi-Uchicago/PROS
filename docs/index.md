# PROS

**Partitioned and Refined Oversampling Sketches.** PROS picks a small,
representative subset (a *sketch*) of the rows of a large data matrix, such
as a few thousand cells out of millions, so that every part of the data,
including rare populations, stays close to some selected row.

![PROS workflow: partition the data, oversample candidates in each block, pool them, and refine the sketch globally](assets/pros-workflow.png)

## Why PROS?

Sketching methods that look at the whole dataset at once (for example
farthest-first traversal or scSampler) cover the data well, but their cost
grows with the dataset. Methods that split the data into blocks and select
inside each block are fast, but a choice made in one block is final, even
when a point from another block would have been better.

PROS keeps the speed of partitioning and makes the local choices
provisional:

1. **Partition** the data into blocks.
2. **Oversample**: in each block, select more candidates than will finally be
   kept (by default ten times as many, `r = 10`).
3. **Refine**: run one global selection over the pooled candidates only.

The last step lets candidates from all blocks compete, and it runs on the
pool rather than on the whole dataset, so it stays cheap.

## A quick example

=== "Python"

    ```python
    import numpy as np
    import pros

    X = np.random.default_rng(0).normal(size=(100_000, 30))  # 100,000 rows
    res = pros.sketch(X, n=2_000, seed=0)

    res.indices          # 2,000 sorted row indices into X
    X_sketch = X[res.indices]
    ```

=== "R / Seurat"

    ```r
    library(Seurat)
    library(prosr)

    sub <- SketchPROS(obj, ncells = 5000)   # uses the "pca" reduction
    ```

## Where to go next

<div class="grid cards" markdown>

-   :material-download:{ .lg .middle } **Install**

    ---

    `pip install pros-sketch` for Python, or the `prosr` package for R and
    Seurat.

    [:octicons-arrow-right-24: Installation](installation.md)

-   :material-rocket-launch:{ .lg .middle } **First sketch**

    ---

    Sketch a NumPy matrix or an AnnData object and use the result.

    [:octicons-arrow-right-24: Quickstart](quickstart.md)

-   :material-language-r:{ .lg .middle } **R and Seurat**

    ---

    `SketchPROS()` for Seurat v5 objects, and a direct comparison with
    `SketchData()`.

    [:octicons-arrow-right-24: R and Seurat](r-seurat.md)

-   :material-tune-variant:{ .lg .middle } **Choose settings**

    ---

    What each option does, sensible defaults, and recipes for common goals.

    [:octicons-arrow-right-24: Choosing settings](configuration.md)

-   :material-check-decagram:{ .lg .middle } **Check quality**

    ---

    Covering radius and the a posteriori certificate: how far a sketch can be
    from optimal.

    [:octicons-arrow-right-24: Evaluating a sketch](evaluation.md)

-   :material-book-open-variant:{ .lg .middle } **Reference**

    ---

    Every function, parameter and result field.

    [:octicons-arrow-right-24: Python API](api.md)

</div>

## What PROS is, and is not

- PROS is **domain-agnostic**: it works on any real-valued matrix where
  Euclidean distance is meaningful. In single-cell analysis, that means a
  reduced embedding such as 50 principal components, not raw counts.
- PROS is a **framework**, not a single algorithm. The partitioner, the
  budget allocation, the local selection rule and the global refinement rule
  are all interchangeable, and global or blockwise versions of existing
  methods are special cases of it.
- PROS selects **existing rows**. It does not create new points, cluster the
  data or summarise it with weights.

## Citing PROS

The accompanying manuscript, *Scalable data sketching through local
oversampling and global refinement*, is under review. Until it is
published, please cite the software: PROS,
<https://github.com/LeiLi-Uchicago/PROS> (citation metadata in
[`CITATION.cff`](https://github.com/LeiLi-Uchicago/PROS/blob/main/CITATION.cff)).
