# How PROS works

This page explains the objective PROS targets, why the three stages make it
fast, and where the certificate comes from. You do not need it to use PROS.

## The objective: cover every part of the data

Given data \(X\) with \(N\) rows and a sketch \(S\) of \(n\) rows, the
covering radius is

\[
R(X, S) = \max_{x \in X} \; \min_{s \in S} \; \lVert x - s \rVert ,
\]

the distance from the worst-covered row to its nearest selected row.
Choosing \(S\) to minimise it is the classical **k-center** problem. It
rewards sketches that leave no region of the data far from a selected row,
which is why such sketches keep rare populations that uniform sampling
misses. Finding the optimum, \(\mathrm{OPT}_n\), is NP-hard.

**Farthest-first traversal (FFT)**, also known as Gonzalez's algorithm,
starts from one row and repeatedly adds the row farthest from those already
chosen. Its covering radius is at most \(2\,\mathrm{OPT}_n\), the best
guarantee possible in polynomial time unless P = NP. But each step scans all
\(N\) rows, so a sketch of \(n\) rows costs on the order of \(N \cdot n\)
distance computations: too slow when both are large.

## Three stages

**Partition.** Split the data into \(B\) blocks (by default with k-means).
Selection inside a block only scans that block's rows.

**Oversample.** Divide a budget of \(r \cdot n\) candidates among the blocks
and select them locally. The candidates form a pool \(P\). How well the pool
covers the data is measured by its own covering radius,

\[
\rho = R(X, P).
\]

Because the pool has \(r\) times more rows than the sketch, \(\rho\) is
small: the pool is a fine, if redundant, summary of the data. The default
*water-filling* allocator makes it as small as possible by always giving the
next candidate to the block that is currently worst covered, which greedily
minimises the largest block radius.

**Refine.** Run one global selection of \(n\) rows over the pool only.
Candidates from every block now compete, so a block that received too many
candidates no longer wastes sketch rows. The cost of this step depends on
the pool size \(r \cdot n\), not on \(N\).

If \(r = 1\), the pool *is* the sketch and the local choices are final, as
in existing partitioned methods. If \(B = 1\), stage 1 already looks at all
the data and gives no speed-up. PROS uses \(B > 1\) and \(r > 1\): the
partition cuts the cost, and the oversampling keeps enough alternatives for
the global step to recover coverage close to a global selection.

## Why the sketch stays close to optimal

Every row of \(X\) is within \(\rho\) of some pool row, so the pool is a
good stand-in for the data. For unmixed FFT refinement, this gives the bound

\[
R(X, S) \le 2\,\mathrm{OPT}_n^{+} + 3\rho ,
\]

where \(\mathrm{OPT}_n^{+}\) is an upper bound on the optimum
(`opt_upper`). PROS reports the right-hand side as `theory_bound`. As \(r\)
grows, \(\rho\) tends to shrink and the bound approaches the guarantee of a global
FFT.

## Where the certificate comes from

The guarantee above holds before the sketch is made. The certificate
instead checks a finished sketch, whatever method produced it.

Run FFT on the full data to \(n + 1\) rows. These rows are pairwise at least
\(\delta\) apart, where \(\delta\) is the covering radius after \(n\) steps.
An optimal sketch of \(n\) rows assigns each of these \(n + 1\) rows to a
nearest centre, so two of them share a centre and are both within
\(\mathrm{OPT}_n\) of it. By the triangle inequality,
\(\delta \le 2\,\mathrm{OPT}_n\), so

\[
\mathrm{OPT}_n \ge \frac{\delta}{2} = \texttt{opt_lower},
\qquad
\frac{R(X, S)}{\mathrm{OPT}_n} \le \frac{R(X, S)}{\texttt{opt_lower}} = \texttt{ratio_upper}.
\]

`ratio_upper` is therefore a proven upper bound on how far the sketch is
from the best possible one. The FFT radius itself gives `opt_upper`, and the
two bounds differ by exactly a factor of two.

## Preconditions

- `ratio_upper` applies to any valid sketch, provided the bounds were
  computed for the same data and sketch size. A cache from
  `pros.opt_bounds()` carries a fingerprint of the data, and PROS rejects a
  cache made for other data.
- `theory_bound` requires unmixed FFT refinement over the pool, and the
  sketch must belong to the pool. `pros.sketch(..., certify=True)` reports it
  only when its settings meet this; for a direct `pros.certificate()` call,
  you assert it with `assume_fft_refinement=True`.
- If `opt_lower` is 0, the ratio is infinite for a positive radius and
  `NaN` when both are 0.
- All quantities use floating-point Euclidean distances; they are numerical
  bounds, not interval-certified ones.
