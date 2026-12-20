# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.28.0] — 2026-12-20

### Changed

- Device conformance: with the suite's floor at SDK 2.34 (#170), the
  `complex-linalg` `DEVICE_KNOWN` category covers only the two cases that
  still fail on the device, `test_dtype[eigh_generalized-complex128]` and
  `test_eigh_randomized_dtype[complex128]`. Complex cholesky / eigh / svd /
  solve / qr / lu passed on the device in window 10.5 (39 of 41 cases). The
  narrowed rules match that run case for case at LNC 2 and 1 (62 xfailed,
  0 XPASS) (#173).
- **`density_purification(method="sp2")`: the last two of the `iters` steps take
  a fixed branch**, `2P − P²` and then `P²`, instead of the trace test (#164).
  - **Why:** after convergence, rounding decides SP2's trace test. A run of the
    same branch doubles the error on one side of the spectrum at every step, so
    the idempotency error of a fixed loop depended on where it stopped. With CPU
    fp32 at n = 1024, gapped, it reached 1.0e-3 (Accelerate sgemm) and 1.9e-3
    (16-wide fp32 k-blocks) at some iteration counts, against a floor of 1e-6 to
    1e-5. Under `MKL_CBWR=COMPATIBLE`, the trn2 host missed the 1e-3 test
    tolerance at 2.71e-3.
  - **Now:** the fixed pair squares the error at both ends of the spectrum. Over
    every count from 46 to 120, CPU fp32 at n = 256 to 2048 ends at its floor:
    at most 2.1e-5, against up to 1.9e-3 before.
  - **What does not change:** the product count, and every history entry but the
    last. On the test grid, density errors agree to two digits and energy
    errors stay at the same level, within 1.6x either way.
  - **What changes:** sp2 results differ in their last bits, so earlier sp2
    digests and idempotency values don't carry over.

### Fixed

- The float64 host guard makes host results contiguous before moving them
  back to the neuron device (`_fp64_to_device`, and the arguments the host
  path hands to a device matvec or preconditioner). LAPACK returns
  column-major views, and a non-contiguous host-to-neuron copy of an 8-byte
  dtype cost about 8 us per element on Trn2 with SDK 2.34: 2.1 s at n = 500
  and 32 s at n = 2000 for a complex128 `eigh`'s eigenvectors, against 1 and
  23 ms contiguous (#176). Values are unchanged.

- **`scripts/bench_gp_precond.py`: the GP input `y` is the same in every process**
  (#163). On the trn2 host, the first float64 `torch.cos` call in a process (MKL
  vector math) at 2 threads gave a different `y` in 8 of 31 fresh processes. A
  cross-run `sha_X` comparison could then blame the solver for a changed input.
  - `synthetic_field` now builds its outputs at 1 torch thread and restores the
    caller's count afterwards.
  - Window 10 found that 1 thread reproduces the modal 2-thread `y` bit for bit,
    so the recorded `sha_X` references stay valid.
  - Every RESULT row now carries `sha_B`, the hash of B's column 0 (`y` in
    float32).
  - The new `setup` subcommand builds and hashes the input alone, and needs only
    torch.

## [0.27.0] — 2026-12-11

### Changed

- **`[torchneuron]` requires `nki>=0.8.0`** (Neuron SDK 2.34), validated on Trn2 in
  window 10.5 ([trnsci#205](https://github.com/trnsci/trnsci/issues/205)). SDK 2.33
  (NKI 0.7.0) is no longer supported on the native path. The `[neuron]` extra (the
  PyTorch/XLA lineage, Trn1) is unchanged.
- CI: the `nki-simulator` job runs nki 0.8.0 only; `nki-simulator (nki 0.8.0)` is
  the required check.

## [0.26.1] — 2026-12-10

### Fixed

- **`gmres_ir` with float64 input no longer raises on an outer correction
  step (#167).** The correction right-hand side was cast to float32 while
  `P, L, U` stay float64 for float64 input, so `P.T @ v` mixed dtypes
  (`RuntimeError: addmv input tensors must have the same dtype`). On the host
  the first float64 LU solve usually meets `tol` and the step never ran. On the
  neuron device it always runs, because device float64 computes at fp32
  precision (#147), and SDK 2.34 rejects the mixed operands. The RHS now takes
  the factor dtype: float32 for fp32, bf16 and fp16 input, as before, and
  float64 for float64 input.

## [0.26.0] — 2026-12-09

### Added

- **`density_purification(F, S, n_occ=...)`: the SCF density without
  eigenvectors (#149, first slice).** Canonical (Palser–Manolopoulos 1998,
  2 products per iteration) or SP2 (Niklasson 2002, 1 product per iteration)
  purification of `XᵀFX`, matrix products only, with a fixed iteration count
  and no host synchronisation inside the loop (each step's branch is a
  `torch.where` on a 0-d tensor), so the loop compiles to one static graph
  (checked with `torch.compile(fullgraph=True)`). `X = S⁻¹ᐟ²` comes from the
  fixed-iteration Newton–Schulz below, or pass any `X` with `XᵀSX = I`
  (rectangular `orthogonalizer(S).X` works). Returns `PurificationResult`: the
  AO projector, `tr(PF)`, idempotency and trace errors, and `tr(P' − P'²)` per
  iteration. Against host fp64 `eigh` on synthetic SCF-like problems
  (`scripts/bench_purification.py`, n = 64 to 2048) fp64 gets `tr(PF)` within
  6e-12 (relative ~1e-15), idempotency ≤ 5e-13 and the eigh density to 1e-12
  (gap 0.5) to 1.5e-9 (gap 1e-6). Iterations to `tr(P' − P'²) < 1e-10`:
  27–42 at gap 0.5, 42–69 at 1e-2, 66–113 at 1e-6. SP2 barely grows with n;
  canonical does at small gaps and does not converge in 150 iterations at
  n = 2048, gap 1e-6.
- **`inv_sqrt_spd_ns(A, iters)`: fixed-iteration mode and minimax first
  iterations (#149).** `iters=k` runs exactly k coupled Newton–Schulz steps
  with no host synchronisation and a norm-bound scaling
  (`min(‖A‖_F, ‖A‖_∞)`); `polynomial="minimax", cond=...` uses the greedy
  minimax odd-cubic step polynomials of "Polar Express" (arXiv 2505.16932),
  about half the Newton–Schulz iterations at the same accuracy (cond 1e6: 13
  against 24). `trnsolver.matfun.ns_iteration_count(cond, tol)` fixes k ahead
  of time. The first step skips the two products with `Z₀ = I`.
  `iters=None` keeps the adaptive behaviour and its defaults.
- **`precision=` GEMM routing for both (#149, trnsci/trnsci#172).** A spec
  (`None`, `"fp32"`, `"fp64"` / `"ozaki1"` / `"ozaki2"` through
  `trnblas.gemm_fp64`, a dict of `gemm_fp64` keywords, a callable) or a list
  of specs per iteration, for staged precision. The iterate stays in the input
  dtype (trnsci/trnsci#176, rule 7). Measured: 20 fp32-product iterations,
  then fp64, restores fp64 idempotency but leaves an fp32-level rotation of
  the occupied subspace (density error 2e-6 at n = 64 to 1e-4 at n = 2048,
  gap 0.5); the energy error is second order in it (1e-12 to 8e-9 relative).
  In fp32 the error is mostly S⁻¹ᐟ² and the basis transforms, not the
  purification: at n = 1024, gap 0.5, `tr(PF)` is off by 7e-3 (1e-5
  relative) all-fp32, and by 1e-5 to 2e-4 with X and `XᵀFX` in host fp64 and
  only the purification in fp32 (bench arm `fp32orth`).
- **`transforms=` for `density_purification`. Float32 on a device defaults
  to `"device"`: the transforms on the device, with only X's orthonormality
  corrected on the host, once per geometry (#149, windows 8 and 9).**
  - `"device"` (the default for float32 F on a device with S or X):
    - `F' = XᵀFX` and `P = X P' Xᵀ` run in F's dtype on F's device.
    - When X is computed here, the fixed Newton–Schulz runs on the device.
      Then `XᵀSX − I` is corrected in host float64 against S as given,
      `X ← X (I − R/2)`, about five host n³ products.
    - `result.X` is that X on F's device. Passing `X=result.X` on later SCF
      iterations leaves nothing on the host.
    - If the device X is too far off to correct, X comes from host float64
      Newton–Schulz, with a warning. The new `result.x_refinements` counts
      the corrections (−1 for that fallback).
  - `"host64"` (opt-in): X, the transforms and the energy in float64 on the
    host. Only the loop runs in F's dtype on F's device, and `result.X` is
    the host float64 X.
  - `"native"`: everything in F's dtype on F's device, X included.
  - `"auto"` resolves to `"native"` on the CPU and for float64, so those
    results are unchanged.
  - **Why `"device"` and not `"host64"`.** In window 9 on Trn2 (sp2, n = 2048
    / 3508), `"host64"`, the previous default, was only 2.8× faster than host
    `eigh` end to end, against 29–54× for its loop alone. Its four host
    products took 3.9 of the 4.2 s per call at 3508, and its first call
    (host Newton–Schulz, 7.3 / 34 s) was slower than `eigh` (2.6 / 12 s).
  - **Accuracy.** Window 8's `"native"` energy error, 2.9e-3 to 3.2e-3 Ha,
    is almost all its fp32 Newton–Schulz X. On the CPU, that X with float64
    transforms is as far off, and `"device"` corrects exactly that. CPU fp32
    at n = 1024–3508 (sp2, κ(S) = 1e4): `"device"` 1.6e-5 to 5.5e-4 Ha,
    `"host64"` 1.2e-5 to 2.7e-4, `"native"` 6.8e-3 to 1.4e-1. The density
    error is within 1.2–4.2× of `"host64"`'s. `docs/api/eigen.md` has the
    table, and window 10 measures the device.
  - Not taken: the transforms through `trnblas.gemm_fp64` on the device.
    Window 9 (trnsci/trnsci#196) found its per-call overhead, per-block
    compile and NEFF load dominant, and it would buy only `"host64"`'s
    accuracy, which a staged SCF's final fp64-class iterations supply.
  - The energy `tr(P'F')` is accumulated in float64 in every mode: row sums
    in F's dtype, then n values to the host. It is no longer rounded to
    fp32's spacing at |E| (6e-5 at |E| = 600).
  - `native` now moves a given X to F's device as well as F's dtype.
- **The SCF pattern: X once per geometry, `X=result.X` after that**
  (docstring and `docs/api/eigen.md`).
- **Compiling the purification loop pays only at n ≤ 1024 on Trn2.**
  Compiled sp2 took 0.0165 s at n = 512 and 0.041 s at 1024 (0.062–0.068 s
  eager). At 2048 it was 0.121 s against 0.091 s eager, at 3508 at parity,
  and the cold compile ran past 19 minutes at both. `density_purification`
  stays eager; the docstring and `docs/api/eigen.md` say when to compile.
- **`scripts/bench_purification.py` and `tests/test_matfun_neuron.py`:** the
  CPU timing harness and the device bench / hardware gate. They run n = 512,
  1024, 2048 and 3508 against host `eigh`, with these arms:
  - native fp32 on the device (it passes `transforms="native"`);
  - host fp64 with `gemm_fp64` products on the device, and the staged arm;
  - `device`: the default, end to end per SCF iteration. fp32 F is on the
    device and fp64 S on the host; the first call builds X and the timed
    calls pass `X=result.X`;
  - `host64`: the same, with host transforms;
  - `fp32orth`: the loop alone, from fp64 F′.

  Rows record the first call and `x_refinements`.

### Changed

- **`cg_block`'s `"ff"` / `"exact"` reductions batch all R columns into one
  trnblas launch (#159).**
  - `_ff_cols`, which serves `_cdot`, `_col_norm` and `_cdot_and_norm`, now
    calls `trnblas.fp64.dot_cols` / `nrm2_cols` (trnblas#145). An
    iteration's `"ff"` reductions are 3 launches and downloads, not 3R.
  - Column j is bitwise equal to its own `dot` / `nrm2`, so each block
    reduction gives the per-column loop's bits. That covers complex blocks
    too: column j is the (re, im) interleave `_flat_real(X[:, j])` gives,
    and the transposing copy is gone.
  - The per-column loop stays as the fallback:
    - for float64 data;
    - for trnblas without the column ops;
    - for an `"exact"` block that the batched exact arm refuses (inf / nan,
      or a product beyond the fp32 TwoProd range). The loop then applies its
      per-column fallbacks.
  - Trn2 window 9, with a box-only patch of this switch (trnsci/trnsci#195):
    on the GP posterior solve (n = 1e5, R = 33, quiet chip), `"ff"` block CG
    ran at **1.027× pairwise** with trnblas's `COLS_FREE = 256`, against
    1.145× for the loop. `sha_X` was identical to the loop's.
  - Re-timing on the device with released trnblas 0.16, and reconsidering
    `cg_block`'s `"pairwise"` default, are next.
- **trnblas >= 0.16 is now required** (runtime and dev extra), for
  `fp64.dot_cols` / `nrm2_cols`.

## [0.25.0] — 2026-12-01

### Added

- **`reduction="ff"`, `"exact"` and `"auto"` in `cg`, `gmres` and
  `cg_block` (trnsci/trnsci#169).** These hand the working-dtype vectors to
  trnblas.fp64:
  - `"ff"`: the double-word `dot` / `nrm2`. Products are exact (TwoProd),
    the lanes accumulate in AccurateDWPlusDW, and the chunk partials get an
    exact host finish.
  - `"exact"`: the integer-limb arm, whose result is the exactly rounded
    dot.
  - `"auto"`: `"host64"` below 3e5 rows, `"ff"` from there.
    `TRNSOLVER_REDUCTION_FF_MIN_N` moves the threshold, and `cg_block`
    reports the mode it used in `info["reduction"]`.

  Measured on Trn2 in window 7, per `_inner` call (ms and correct bits on
  fp32 CG vectors):

  | n | `"ff"` | `host64` | `pairwise` | `"exact"` |
  |---|---|---|---|---|
  | 1e5 | 0.57 (52.5 b) | 0.33 (32.1 b) | 1.44 (29.4 b) | 0.76 (53 b) |
  | 1e6 | 1.37 (53 b) | 1.80 (35.0 b) | 1.95 (30.7 b) | 2.05 (53 b) |
  | 1e7 | 2.57 (53 b) | 38.9 (38.0 b) | 2.10 (27.8 b) | 7.90 (53 b) |

  - All three new modes are LNC-invariant through the kernels' fixed
    order, which depends on n only.
  - The trnblas CPU reference matches the kernels bit for bit, so host
    tensors give the device's bits.
  - The projected preconditioner's Qᵀ V keeps the pairwise blocked product
    under these modes.

  Applications: the GP exemplar's `cg_block` (trnsci/trnsci#109) and
  preconditioned solves. `scripts/bench_cg_reduction_ff.py` times each
  mode per CG iteration and end to end at n = 1e5, 1e6 and 1e7, for the
  next device window. `tests/test_cg_reduction_ff_neuron.py` holds the
  device checks, including a gated LNC=1 vs LNC=2 test.

### Changed

- **`cg` and `gmres` default to `reduction="auto"` (trnsci/trnsci#169).**
  The default was `"pairwise"`. This changes the solution bits of existing
  runs; `reduction="pairwise"` or `TRNSOLVER_CG_REDUCTION=pairwise`
  (`TRNSOLVER_GMRES_REDUCTION` for gmres) restores them. On Trn2 in
  window 8, `cg` took the same 89 iterations in every mode, and `"auto"`
  was at or below `"pairwise"` per iteration at every measured n, with
  44–53 correct bits in the inner products against 17–25:

  | n | `pairwise` | `host64` | `"ff"` | `"auto"` |
  |---|---|---|---|---|
  | 1e5 | 10.33 | 7.53 | 7.96 | 7.48 (`host64`) |
  | 3e5 | 17.39 | 14.78 | 14.78 | `"ff"` |
  | 1e6 | 37.67 | 36.87 | 35.60 | 35.60 (`"ff"`) |

  (ms per iteration.) `gmres` goes through the same reduction code and
  takes the same default; it has not been timed on the device yet.
- **`cg_block` (and the projected preconditioner) keep `"pairwise"` as the
  default.** `"auto"` launches one trnblas reduction per column, and at
  R = 33 it was 28% slower per iteration than `"pairwise"` at n = 1e5
  (68.0 against 53.2 ms) and 16% slower at 1e6 (553 against 477 ms). The
  default will be re-timed when column-batched reductions (trnblas#142)
  land.
- **`"auto"` threshold: 3e5 rows** (`TRNSOLVER_REDUCTION_FF_MIN_N`
  default 300000). Window 7's per-call timings had put the crossover near
  5e5; per `cg` iteration in window 8, `host64` and `"ff"` reach parity at
  3e5 (14.78 ms each). `"ff"` is faster above that, and `host64` is
  0.2–0.4 ms faster below.
- **trnblas >= 0.14 is now a runtime dependency**, for `trnblas.fp64`
  behind the new reduction modes. trnblas needs only torch and numpy. The
  dev extra's floor also moves from 0.9 to 0.14.

## [0.24.0] — 2026-11-28

### Added

- **Device conformance runs are signal-only (trnsci/trnsci#35).** On a
  device run (`--backend nki --conformance-device neuron`), the known
  platform-limit cases in `tests/test_conformance.py` are marked
  `xfail(strict=False)` by category rules: `complex-linalg` (41 cases, #98)
  and `device-fp64` (60 cases, #147, which takes over #144's
  `test_gmres_truncated[2-2]` marker). CPU runs are unchanged and still run
  every case. The run ends with a summary (passed, xfailed and XPASS by
  category, NEW failures); `--conformance-json PATH` writes it as JSON, and
  `scripts/conformance_expect.py` merges chunked runs and exits 1 on NEW
  failures. Test-only; no library change.

### Fixed

- **`subspace_filter_kernel` / `subspace_step_kernel` PSUM accumulation
  groups now open with a matmul write (trnsci/trnsci#185).** The kernels
  zeroed PSUM tiles with `nl.zeros(..., buffer=nl.psum)` (a memset) and then
  accumulated into them with `nisa.nc_matmul(..., accumulate=True)`. The
  `nc_matmul` docs make that undefined behaviour on NeuronCore-v3 (Trn2):
  accumulating onto PSUM that a non-matmul instruction initialised is not
  supported, and the first write must use `accumulate=False`. Device results
  matched the references so far, but they relied on that behaviour. The five
  sites (the on-chip `X Q` fold, the F-apply, the residual-norm reduction,
  the Gram blocks and `E = Y - X M`) pass `accumulate=(j > 0)` over their
  static loops, and their PSUM tiles are plain `nl.ndarray`s, so the
  redundant memsets are gone. The two `matmul_kernel` variants in
  `nki/dispatch.py` already wrote with `accumulate=False` and are unchanged.
  Simulator outputs are bitwise equal to 0.23.0 at the test shapes. A new
  static lint (`tests/test_psum_accumulate_lint.py`) fails when a zeroed
  PSUM tile is a matmul accumulation target, or when a tile is only ever
  accumulated into.

## [0.23.0] — 2026-11-10

Validated on Trn2 (trn2.3xlarge, Neuron SDK 2.33.0, native TorchNeuron) — see trnsci/trnsci#35.

Headline: `solve_spd` reads `B.shape == A.shape[:-1]` as a batch of vectors in every case, as `torch.linalg.solve` does (#130, completes #79; breaking for the formerly ambiguous shape). `cg`, `gmres` and `cg_block` reductions over n no longer depend on the LNC split (#128). `pivoted_cholesky(pad_rows=True)` keeps a device `rows_fn` to a few shapes (trnsci/trnsci#109). `occupied_subspace` raises on complex F (#132).

### Added

- **`pivoted_cholesky(..., pad_rows=True)`: a few data-independent `rows_fn`
  shapes (trnsci/trnsci#109).** With `block` > 1, the number of pivots a
  round accepts depends on the values of K, so a device `rows_fn` (one NEFF
  per shape) compiled in almost every round. A compile-only pre-warm could
  not reach those shapes, because the pivots depend on the data. The GP n = 1e6
  build hit 57 compiles in 63 calls and went from 143 s to 207 s.
  `pad_rows=True` pads each call to a power of two, capped at `block`, by
  repeating the last index, and drops the extra rows. That leaves at most
  ⌈log₂ block⌉ + 1 shapes. The factor is bitwise unchanged. The default is
  False, so `rows_fn` callers that need distinct indices are unaffected.
  Trn2, n = 1e5, cold NEFF cache, one logical core: 21 → 3 shapes, rows
  83.6 → 16.5 s, build 100.3 → 29.1 s.
- **`scripts/bench_gp_precond.py`:** `--pad-rows` (on by default), `--prewarm`
  (compiles every padded shape first, which also works in compile-only mode),
  and `host_s`, the host fp64 part of `cholesky_s`. `cholesky_s` includes the
  device rows (`rows_s`). Read that way, the window-5 "cholesky 150 s against
  90 s" was 82 s against 80 s on the host, plus the cold compiles.

### Changed

- **`solve_spd` reads an ambiguous `B` as a batch of vectors, as
  `torch.linalg.solve` does (#130, completes #79). Breaking for callers who
  pass that shape.** With A `(*, n, n, n)` and B `(*, n, n)` (`B.shape ==
  A.shape[:-1]` and A's last batch dim equals n), `B` is now `(*, n)`
  vectors and the result is `(*, n, n)`. 0.22.1 and earlier read it as
  `(*, n, k)` matrices broadcast over A's batch and returned `(*, n, n, n)`;
  0.22.1 warned with a `FutureWarning` (#131), which is removed. For the old
  result, pass `B.unsqueeze(-3)` for a 3-D A, or `B.unsqueeze(0)` in
  general; both mean the same in every release. The same holds with
  `iterative_refinement=True`. The conformance case `solve_spd_vec-batch{N}`
  passes (it was `xfail(strict=True)`).

### Fixed

- **`cg` and `gmres` no longer depend on the LNC split (#128).** They take
  `reduction=` as `cg_block` does: `"pairwise"` (the default for both),
  `"host64"` or `"device"` (the previous code). `None` reads
  `TRNSOLVER_CG_REDUCTION` for `cg` and `TRNSOLVER_GMRES_REDUCTION` for
  `gmres`. On the device, `rᴴz`, `pᴴAp`, the norms and the Gram-Schmidt
  dots are now elementwise products, folded by the same fixed tree and
  finished in float64 on the host. `gmres` also forms `x + V y` as
  fixed-order axpys. Host tensors keep their float64 products. Trn2, LNC=2,
  n = 1e5, the GP `KernelOperator` on one vector (289 ms per call):
  `cg` goes from 299.7 to 299.9 ms per iteration (+0.1%), and `gmres` from
  375.9 to 337.6 ms (−10%, because the old path cast to float64 on the
  device for every dot).
- **`cg_block` no longer depends on the LNC split (#128).** Device aten
  reductions over n (`sum`, `vector_norm`, matmul) add in an order that
  depends on how the work is split across logical cores. On Trn2 at
  n = 1e5, R = 33, `cg_block`'s inner products differed by 4.9e-4 between
  LNC=1 and LNC=2, and the GP posterior mean by 4.5e-4. The new
  `reduction=` argument (or `TRNSOLVER_CG_REDUCTION`) chooses how the inner
  products and norms reduce over n:
  - `"pairwise"` (the new default): zero-pad the rows to m · 2^L (m ≤ 64),
    fold with L elementwise adds of contiguous halves on the device (a fixed
    tree that depends on n only), then sum the m leaves in float64 on the
    host. It is about 2x more accurate than the device sum.
  - `"host64"`: copy the whole (n, R) product to the host and reduce it in
    float64. This is the most accurate option, at one (n, R) D2H per
    reduction.
  - `"device"`: the previous device sums. They are fastest, but
    LNC-dependent; this mode is kept for performance comparison.

  The residual norm and rᵀz now share one fold, so the default costs two
  small host syncs per iteration. `PivotedLowRankPreconditioner(apply=
  "projected")` takes the same `reduction=` for its two Qᵀ V reductions
  (#117). With `"pairwise"`, it forms them as 128-row block products in one
  bmm, folded in the same fixed order. `pivoted_lowrank_preconditioner` and
  `slq_logdet` pass `reduction` through. The float64 policy and
  `TRNSOLVER_REQUIRE_NKI` behaviour are unchanged.

- **`occupied_subspace` with a complex Hermitian F raises `TypeError` (#132).**
  0.21.0 through 0.22.1 cast a complex64 / complex128 F to float32, dropping
  its imaginary part, and returned the occupied subspace of `F.real` with no
  error or warning (at n = 12: lowest eigenvalue -7.50 against the right
  -7.14). The filtered subspace iteration is real, so complex F now raises;
  use `eigh` for a complex Hermitian F. Integer and half-precision F are
  still upcast to float32.

## [0.22.1] — 2026-11-07

Validated on Trn2 (trn2.3xlarge, Neuron SDK 2.33.0, native TorchNeuron) — see trnsci/trnsci#35.

Headline: solve_spd emits a FutureWarning for the ambiguous B shape, A (*, n, n, n) with B (*, n, n), ahead of the 0.23.0 switch to torch's reading (#79, #131); inv_spd no longer passes that shape internally.

### Deprecated

- **`solve_spd(A, B)` with an ambiguous B: A `(*, n, n, n)`, B `(*, n, n)`
  (#79).** In this case `B.shape == A.shape[:-1]` and A's last batch dim equals n.
  `solve_spd` reads B as `(*, n, k)` right-hand-side matrices broadcast over
  A's batch and returns `(*, n, n, n)`; `torch.linalg.solve` (and
  `trnsolver.solve`) read it as a batch of vectors and return `(*, n, n)`.
  The result is unchanged in 0.22.1, but the call now emits a `FutureWarning`
  (once per call site). In 0.23.0 `solve_spd` switches to torch's reading
  (#130). To be explicit, pass `B.unsqueeze(-1)` for a batch of vectors, or
  `B.unsqueeze(-3)` to broadcast one shared matrix. Both forms mean the same
  in every release. For a 3-D A, `B.unsqueeze(-3)` is today's result; with
  more batch dims, `B.unsqueeze(0)` is. `inv_spd` no longer passes that shape
  internally, so a batched A with batch dim n does not warn.

## [0.22.0] — 2026-11-04

Validated on Trn2 (trn2.3xlarge, Neuron SDK 2.33.0, native TorchNeuron) — see trnsci/trnsci#35.

Headline: `cg_block` / `cg_block_ir` block CG and pivoted-Cholesky low-rank preconditioners for matrix-free operators (#97, #114); out-of-core and streamed DF-RHF + DF-MP2 at large basis on Trn2 (#15, trnsci/trnsci#115); cached eager NKI handles; and the trnsci float64 policy with a dtype guard at the kernel boundary. The `[dev]` extra now requires trntensor>=0.24 (`AuxStream`, trntensor#102).

### Performance

- **Eager NKI kernel calls skip the per-call handle rebuild and the custom-op
  layer (same fix as trnblas#92).** On the native path a `trnsolver::`
  custom-op call cost about 0.1 ms of host time before the kernel was queued,
  against 0.016 ms for aten. Most of it went to nki's `Kernel.__call__`,
  which rebuilds the torch handle on every call, plus the `torch.library`
  layer. `dispatch._launch` now calls a `torch_neuronx.wrap_nki` handle built
  once per kernel; `static=` arguments (the Jacobi `onezero`) get the op
  body's `int()`. On trn2 (LNC=2), a `matvec` launch drops from 0.121 to
  0.032 ms of issue time (e2e 0.203 to 0.130 ms) and a 128x128x32 `matmul`
  from 0.123 to 0.032 ms (e2e 0.196 to 0.117 ms). `eigh` itself is host-bound
  and gains less: n=32 on the Householder kernels 86.7 to 76.1 ms, a 4x32x32
  Jacobi batch 6.10 to 5.95 ms. Results are bit-identical. `torch.compile`,
  requires-grad, int64 and tensor-subclass inputs keep the custom op, as
  does the folded `occupied_subspace` pass (`subspace_step`) for now.
  `TRNSOLVER_NKI_EAGER_HANDLE=0` turns this off;
  `scripts/bench_eager_handle.py` measures it.

### Added

- **`run_scf(guess=...)`: a minao initial guess, or given occupied orbitals (trnsci/trnsci#115).**
  - `"core"` is the default and keeps the old behaviour.
  - `"minao"` takes PySCF's superposed atomic densities (`minao_density`) as natural orbitals in the kept orthonormal basis (`guess_orbitals`).
  - An `(n, nocc)` tensor is S-orthonormalised and used directly, for example to restart.
  - Why: from the core guess, fp32 DIIS did not converge for alkane69 / cc-pVDZ (n_ao 1666) in 40 iterations, on either `subspace` or `orth`, with the energy wandering between -1900 and +9500 Eh. J and K matched the CPU to 5e-6 relative. From minao it converged in 6 iterations.
  - `bench_scf_ladder.py` now defaults to `--guess minao`. `scf_df_rhf.py` and `scf_df_mp2.py` take `--guess`.
- **`pivoted_cholesky(..., block=, sub_fn=, relax=)`: block row requests
  for the pivoted-Cholesky build (#114).**
  - A round takes the `block` largest remaining diagonals as candidates and
    picks pivots greedily from their exact c × c Schur complement. It
    accepts a candidate while its diagonal is at least `relax` times the
    largest one outside the round. With `relax=1` that is the one-row
    algorithm's pivot sequence (up to ties).
  - The accepted pivots' rows come from one `rows_fn` call, so a device
    kernel evaluation (`trnsparse.kernel_matmul(X, X[idx], I)`) makes one
    launch per round. One GEMM gives the Schur rows and one triangular
    solve the new columns, in float64 on the host, independent of the
    device's reduction order.
  - `sub_fn(idx)` gives `K[idx][:, idx]`, so only accepted rows are
    requested. Without it, every candidate row is.
  - GP kernel (RBF, ℓ = 0.15, d = 3, rank 1024, CPU), with
    `block=512, relax=0.5`:
    - n = 10⁵: 26 calls instead of 1024, 0.85 s against 4.1 s;
    - n = 10⁶: 61 calls, 11.3 s against 34.6 s, with fp32 kernel rows. Two
      host threads; the factor adds 4.5 s (`"host64"`) or 5.2 s
      (`"projected"`).
  - CG iteration counts are unchanged at n = 2×10⁴, 5×10⁴ and 10⁵.
  - The default `block=1` keeps one row per step. The factor is now
    stored row-major internally, so appending a column is stride-1.
- **`PivotedLowRankPreconditioner(..., apply="projected")`: an fp32
  on-device apply that does not cancel (#114).**
  - Q is an orthonormal basis of L's range, from the Gram matrix LᵀL in
    float64 on the host (one n × k × k GEMM; no n × k QR).
  - The apply is `Q (Σ² + sI)⁻¹ QᵀV + (I − QQᵀ)V/s`, with the projection
    applied twice: four (n × k) GEMMs on the device, no host round trip.
  - The single-pass Woodbury form (`"native"`) leaves an error of about
    u·√k·‖V‖ along the captured subspace, which the 1/s weight amplifies.
    The second pass removes it. What remains is orthogonal to Q and
    perturbs the preconditioner only to second order.
  - CPU, fp32 operator, R = 33, rank 1024, tol 1e-6, `"host64"` against
    `"projected"`:
    - n = 2×10⁴, noise 1e-2: 10 and 10 iterations. Posterior mean against
      scipy `cho_solve`: 6.0e-5 and 6.1e-5.
    - n = 2×10⁴, noise 1e-3: 30 and 30.
    - n = 5×10⁴: 20 and 20.
    - n = 10⁵: 20 and 20 (column maximum 15 and 15). The posterior means
      differ by 6.4e-5.
    - `"native"` does not converge in 150–200 iterations on the same cases.
  - Opt-in. `apply="auto"` is unchanged: `"host64"` for a non-float64 L.
  - `tests/test_block_neuron.py` holds the device gates: apply accuracy on
    the device, CG iterations against `"host64"`, and a build from device
    rows.
- **`cg_block`: block CG for many right-hand sides on matrix-free operators (#97).**
  - R independent preconditioned CG recurrences, one per column of an (n, R)
    B, driven by ONE operator call A(P) on the whole block per iteration.
    The GP exemplar (trnsci/trnsci#109) gets the posterior-mean solve and
    every log-det probe solve from the same applications.
  - Converged columns freeze through `torch.where` masks (α = β = 0) and the
    block keeps its shape. Zero columns return zero, converged at
    iteration 0.
  - The host reads the convergence state only every `check_every`
    iterations. That changes when the loop stops, never the solution.
  - `info` has per-column iterations, the converged and breakdown masks,
    the recurrence residual, and a true residual ‖B − A X‖ / ‖B‖ from one
    extra call at the end. Report both: on an RBF kernel + 1e-4 I
    (n = 2000), fp32 recurrence residuals of 1e-4 had true residuals of
    0.05–0.5.
  - `return_coeffs=True` adds per-column α, β histories and r₀ᵀ M r₀.
- **`PivotedLowRankPreconditioner(..., apply="auto")` applies in float64 on
  the host for a non-float64 L.** The Woodbury form V − W (Wᵀ V) cancels
  (W Wᵀ is within s/λ of the identity on the captured subspace), so in fp32
  the applied operator is wrong by up to u·√k·λ/s there. On a GP with
  noise 1e-3 (n = 2×10⁴, rank 1024) fp32 preconditioned CG did not
  converge in 150 iterations; with the host-float64 apply it converges in
  30, against 20 in full float64. `apply="native"` keeps the old
  on-device path.
- **`cg_block_ir`:** fp32 inner `cg_block` inside a float64 host refinement
  loop, the same shape as `gmres_ir`. Returns a float64 host X and
  per-outer-step true residuals. With the pivoted preconditioner it reaches
  1e-10 relative residual on that matrix where fp32 alone stalls.
- **`pivoted_cholesky(diag_fn, rows_fn, rank)` and
  `pivoted_lowrank_preconditioner(diag_fn, rows_fn, rank, shift)`:** rank-k
  greedy pivoted Cholesky from the diagonal plus one row of K per step. The
  preconditioner applies (L Lᵀ + shift I)⁻¹ as two (n × k) GEMMs, through
  the low-rank-plus-diagonal inverse identity (k × k factor built once, in
  float64 on the host). It also has `logdet()` (matrix determinant lemma)
  and `sample()` (probes from N(0, L Lᵀ + shift I)). On the RBF matrices
  above, rank 100 cuts CG iterations by about 10×.
- **`lanczos_tridiag_from_cg` and `slq_logdet`:** Lanczos tridiagonals from
  CG coefficients, and stochastic Lanczos quadrature for log det(A) over one
  `cg_block` of probes. Probes are Rademacher, or N(0, P) when preconditioned
  (log det P is then exact and only the remainder is estimated). Within 4
  standard errors of `torch.linalg.slogdet` at n = 1024 with 64 probes.

- **`scripts/bench_scf_ladder.py`: a DF-RHF + DF-MP2 size ladder (#15).**
  - **Systems.** Linear alkanes C_k H_{2k+2} and k-water clusters, both
    synthetic geometries, in cc-pVDZ, aug-cc-pVDZ and cc-pVTZ with
    -jkfit. k is picked for each basis to land nearest 500, 1000, 1658
    (C40H82 / aug-cc-pVDZ), 2500 and 3500 AOs, which gives 30 systems.
  - **`--dry-run`** computes no integrals. Per system it gives:
    - sizes, the fp32 B, PySCF's in-core build memory and B_ia;
    - logical cores and chips needed to hold B resident (20 GB per 24 GiB
      core);
    - the window plan: trn2.3xlarge resident, trn2.3xlarge streaming from
      host RAM or NVMe, or trn2.48xlarge resident on N chips;
    - rough per-iteration and MP2 times, scaled from the window-3
      measurements.
  - **Otherwise** each system up to `--max-nao` runs end to end:
    - the out-of-core build (time, peak RSS);
    - the fp32 SCF (noise-aware convergence; `--solver auto` picks
      `subspace` with `refresh=None` above 1200 AOs, as window 3 found);
    - the float64 E_HF at the SCF orbitals and DF-MP2;
    - PySCF DF-RHF + DF-MP2 on the same jkfit basis, with a matched
      linear-dependency threshold, up to `--ref-max-nao`.
  - Output is a `RESULT` JSON line per system and a markdown table.
    `--out` saves the rows.

- **`examples/scf_df_mp2.py`: DF-MP2 on top of the converged DF-RHF (#15).**
  - `canonical_orbitals` builds one Fock matrix at the SCF's occupied orbitals
    (streamed J/K, float64 on the host by default) and diagonalises it in the
    orthogonalizer's basis.
  - `df_mp2` forms `B_ia^P` aux chunk by aux chunk with
    `trntensor.AuxStream.ao_to_mo`, into host memory or a `.npy` memmap
    (`bia_path`). The energy comes from `trntensor.mp2_energy` when `B_ia`
    fits one device, else from `trntensor.mp2_energy_blocked` over occupied
    blocks, with pairs dealt over `devices`.
  - `run_mp2` chains them and returns E_HF (float64 at the SCF orbitals),
    E_corr, E_total and stage times. `frozen` freezes the lowest occupied
    orbitals.
  - It uses the SCF's jkfit basis, the same one PySCF's `mp.dfmp2.DFMP2`
    uses on a density-fitted mean field.
  - Against PySCF: water/cc-pVDZ fp64 is within 1.1e-9 Eh of E_MP2. A fp32
    SCF with a fp32 transform and energy is within 2.7e-7 Eh at C4H10
    (`tests/test_scf_df_mp2.py`).
  - A fp32 canonical Fock costs 4e-6 Eh there, which is why the float64
    host Fock is the default (`--fock-on-device` to override).

- **`examples/scf_df_rhf.py`: J/K streamed over aux chunks (#15).**
  `DFJK(stream=True)` (and `run_scf(jk_stream=..., jk_resident_gb=...,
  jk_prefetch=...)`) hands B to `trntensor.AuxStream` (trntensor#102).
  - Aux chunks are under 2 GiB, below the 4 GiB transposed-LHS limit of
    aws-neuron-sdk#1457, and dealt round-robin over `jk_devices`
    (`neuron:0..3`).
  - Chunks are kept resident up to `DEVICE_RESIDENT_GB` = 20 GB per
    NeuronCore (one LNC=2 core has 24 GiB) and uploaded every iteration
    otherwise. A loader thread works one chunk ahead per device, so the
    upload overlaps the kernels on the previous chunk.
  - J and K come from one pass: `df_coulomb` + `df_exchange` per chunk, with
    each streamed chunk uploaded once.
  - The default streams an out-of-core `DFStore` B from its memory-mapped
    chunk files when trntensor has `AuxStream`. In-memory B keeps the
    resident blocks as before.
  - The float64 re-evaluation `energy_at_orbitals` streams too, so it no
    longer needs a float64 copy of B.
  - `info["stream"]` records the chunk count, width, resident count and the
    bytes streamed / wait / load time per iteration.
  - Flags: `--jk-stream`, `--resident-gb` and `--jk-devices` on the example;
    `--jk-stream`, `--resident-gb` and `--prefetch` on `bench_scf.py`.
  - J/K are identical to the block path on one and three devices,
    all-streamed or all-resident, with or without host pack (CPU tests).
    The tests skip without `AuxStream`.

- **`examples/df_store.py`: out-of-core DF integrals (#15).** At n_ao 1658
  PySCF's in-core build held two float64 copies of B (133 GB, over the 124 GB
  host), and window 3 had to go through a 67 GB HDF5 file and a separate fp32
  conversion.
  - `build_pyscf_store` computes `B = (mn|P) L^{-T}` a block of AO shell rows
    at a time (PySCF `int3c2e`, `aosym="s2ij"`, then a triangular solve with
    the metric's Cholesky factor, or PySCF's eigen fallback) and writes each
    block's packed rows straight into the chunk files. Peak host memory is
    one row block (1 GiB by default) plus the metric. It is the same tensor as
    `df.incore.cholesky_eri` (CPU test, 1e-12).
  - The store is a directory: `meta.json`, `system.pt` (H, S, nocc, e_nuc,
    reference) and one C-contiguous `(npair, nq)` `.npy` file per aux chunk.
    The chunks are 128-multiples under 2 GiB, below the 4 GiB
    transposed-LHS limit (aws-neuron-sdk#1457). Each is one sequential read,
    and memory-mapped without a copy.
  - `DFStore` serves `B.shape`, `B.dtype` and `B[:, q0:q1]`, so `DFJK`
    takes it as is, plus per-chunk loaders for streaming. fp32 by default:
    33.4 GB at n_ao 1658.
  - The synthetic H2-lattice integrals are generated in pair-row blocks too
    (`h2_lattice(n, store=...)`).
- **`make_system` goes out of core by default above `OUTCORE_GB` = 16 GB of
  estimated build memory** (`outcore=True|False|None`). Stores go under
  `store_dir` (default `$TRNSCI_DF_DIR` or `~/.cache/trnsci/df`), and a
  finished store is reused without recomputing anything. With an
  out-of-core build the PySCF reference energy is off unless asked for, and
  uses PySCF's own DF build. `--outcore`, `--store-dir` and `--store-dtype`
  on the example; `--outcore` and `--store-dir` on `bench_scf.py`.
- **`pyscf:water<k>`**: a synthetic cluster of k water molecules on a 3.1 Å
  cubic lattice with seeded orientations. `pyscf_mol` / `pyscf_sizes` give
  the molecule and its basis sizes without computing integrals.

### Changed

- **`bench_scf_ladder.py --dry-run` uses the window-4 Trn2 measurements (trnsci/trnsci#115).**
  - The build is scaled by npair · naux² (the triangular solve), from 1215 s on 2 pinned host threads at n_ao 1658. Before, it was npair · naux from the Mac's 12 threads, about 10× low on the box.
  - A streamed layout keeps the per-core budget less three chunks of headroom resident, about 60 GB per chip, not 80. That matches #109's `default_resident_bytes`.
  - DF-MP2 is costed at the measured 5.8e13 multiply-adds/s per chip.
  - At water61 / aug-cc-pVDZ the planner now gives 54 GB/it streamed (measured 49.7 under the earlier two-chunk rule), 4.9 s/it (measured ≈ 6), MP2 71 s (measured 69) and a 6290 s build (10051 s measured, sharing the CPUs).

- **float64 policy for the NKI kernels (#89, trnsci/trnsci#35; the same rule
  across the trnsci suite).** Every trnsolver kernel computes in FP32, and
  Trainium computes float64 at FP32 precision on device. Where an FP32
  input would run the kernels (`eigh` on the Householder path,
  `eigh_generalized` through it, `eigh_randomized`, `eigh(method="jacobi")`,
  the auto Jacobi region, `occupied_subspace`):
  - **backend `auto`: float64 under `auto` now computes in torch at float64
    accuracy (previously cast to fp32 on the NKI path).** `eigh` and
    `eigh_generalized` take `torch.linalg.eigh`, the Jacobi entries the torch
    Jacobi, the auto Jacobi region the default aten dispatch,
    `occupied_subspace` its torch filter, `eigh_randomized` `torch.matmul`.
    Affected: `eigh` / `eigh_generalized` float64 on the Householder path ran
    the FP32 kernels in 0.21.0 (#84; before that, 0.4.0 through 0.20.0, it
    gave garbage); this lands in 0.22.0.
  - **backend `nki`: float64 runs the FP32 kernels and returns float64, with
    one `UserWarning` per op** (the first call of each op) saying that
    precision is reduced to fp32. This now also applies to the Jacobi
    kernels and `occupied_subspace` (through 0.21.0 they took torch for
    float64) and to `eigh_randomized` (a compile error on Trn2 through
    0.21.0).
  - **`TRNSOLVER_REQUIRE_NKI=1`: float64 raises `NotImplementedError` on every
    kernel path**, under either backend, as trnblas does (trnblas#69). This
    takes precedence over the `nki` cast. **Callers of
    `eigh(method="jacobi")`, the auto Jacobi region and `occupied_subspace`
    with float64 input under `TRNSOLVER_REQUIRE_NKI=1` now get
    `NotImplementedError`** where through 0.21.0 they got a float64 torch
    result; `eigh` / `eigh_generalized` float64 under it raise where 0.21.0
    ran the FP32 kernels.
  - **Result dtype:** always what the pytorch backend returns for the same
    inputs, for float32, float64, bfloat16, float16 and mixed-dtype operands
    (e.g. `eigh_generalized` with a float64 B), including after the FP32
    kernels.
  - **float64 on the `neuron` device is computed on the host under `auto`.**
    Device aten computes float64 at fp32 precision (measured on Trn2), so
    "torch at float64 accuracy" did not hold for device-resident input.
    Every public op now copies a float64 / complex128 operand on the
    `neuron` device to the host, computes there and returns the result on
    the original device in float64 / complex128, with one `UserWarning` per
    op ("float64 on the neuron device is computed on the host for float64
    accuracy (device arithmetic is fp32); pass float32 to stay on device").
    **`TRNSOLVER_FP64_ON_DEVICE=1` keeps device aten (fp32 precision)** for
    callers who prefer speed. Host-resident float64 and backends `nki` /
    `pytorch` are unchanged. **Under `TRNSOLVER_REQUIRE_NKI=1` a float64 /
    complex128 operand on the `neuron` device now raises
    `NotImplementedError` at every public op** (backends `auto` and `nki`,
    no host copy, ahead of `TRNSOLVER_FP64_ON_DEVICE=1`). Before, the routes
    with no kernel (`solve_spd`, `inv_spd`, `pinv`, `cg`, `gmres`, ...) ran
    device aten at fp32 precision with no error. One decorator
    (`nki.dispatch._fp64_host_guard`) holds the rule; the preconditioner
    constructors (`jacobi_` / `block_jacobi_` / `ssor_preconditioner`), which
    return closures, use `_fp64_host_preconditioner`: the closure computes on
    the host and returns `z` on `r`'s device. The block CG routes (#97)
    follow the same rule: `cg_block` is guarded; `pivoted_cholesky` builds
    in float64 on the host for every input (#117, one row or batched with
    `rows_fn` / `sub_fn`), so a device-resident float64 diagonal needs no
    extra host route and L returns to its device; and
    `PivotedLowRankPreconditioner`'s `apply="auto"` and `apply="projected"`
    (#117, an on-device apply) pick `"host64"` for a float64 L on the device
    (one `UserWarning`). `cg_block_ir` already refines in float64 on the host.
  The library has no complex kernels; complex input keeps its aten / torch
  routes (#65). Paths where an FP32 input would not run a kernel either (the
  aten cutover, the XLA lineage for Jacobi) are unchanged.

- **`examples/scf_df_rhf.py`: a noise-aware convergence test for fp32
  (#15).** `run_scf(conv="auto"|"energy"|"density")`; `"auto"` keeps the
  energy test in float64 and uses `"density"` otherwise.
  - `"density"` stops when the commutator rms(FPS − SPF) < `d_tol` and the
    density change rms(P_k − P_{k−1}) < `p_tol` (fp32 defaults 1e-5 and
    1e-5). The energy only has to be inside its own rounding noise:
    |dE| < max(`e_tol`, `e_noise_mult` · σ_E), with σ_E = ε · ½ Σ|P||H + F|
    computed on the device each iteration, in the same single host copy.
  - Why: at |E| = 1562 Eh one fp32 ulp is 1.9e-4 Eh, and the energy sum
    rounds above that, so a fixed energy delta (the old relative 2e-7 test)
    sat at its noise floor at n_ao 1658.
  - On the CPU it converges as fast as or faster than the energy test, with
    the float64 energy at the fp32 orbitals within 1.4e-8 Eh of the fp64
    run (h2-lattice:16/32, benzene/cc-pVDZ). With ±3e-5 Eh of injected
    energy jitter the energy test never stops and the density test does
    (test).
  - Both norms are taken in the orthonormal basis of the kept subspace,
    `Xᵀ(FPS − SPF)X` and `XᵀS dP S X`. In the AO basis, with functions dropped
    by the orthogonalizer, the commutator keeps a floor along the dropped
    directions: 4.7e-7 at a converged float64 C12H26 / aug-cc-pVDZ
    (canonical 1e-6), which never passed the float64 1e-7 test and ran to
    `max_iter`. In fp32, X's 1/sqrt(s_min) amplified the AO dP noise to
    4e-5. Now that system converges in 33 iterations in float64.
  - The commutator threshold is noise-aware too:
    max(`d_tol`, `d_noise_mult` · σ_d) with σ_d = ε max|F| max|X|. The fp32
    floor there is 1.3e-4 against σ_d = 1.2e-4, and the float64 energy at
    those orbitals is 4e-5 Eh above fp64. That is the fp32 conditioning
    limit window 3 met at n_ao 1658.
  - `info["history"]` holds per-iteration `dE`, `err_rms` and `dp_rms`;
    `info["e_noise"]` the last σ_E. `--conv` on the example and
    `bench_scf.py`.

- **`examples/scf_df_rhf.py`: `DFJK` packs P and unpacks J on the host above
  1e6 pairs (#87).** At n_ao = 1658 (npair 1.4e6) the two device gathers in
  `DFJK.j` (`index_select` with npair and n² indices) compiled for over
  40 min each, so window 3 patched them out in the driver. Now
  `DFJK(host_pack=None)` (and `run_scf(jk_host_pack=...)`,
  `bench_scf.py --host-pack auto|on|off`) does that by default off the CPU
  when npair > `HOST_PACK_NPAIR` = 1e6: an 11 MB copy each way per iteration
  at that size. The J values are bit-identical to the device-gather path
  (CPU test).

### Fixed

- **`run_scf` releases its device integrals before it returns (trnsci/trnsci#115).**
  The DFJK's resident chunks (or blocks) were left for the garbage collector.
  A second `run_scf` on the same system, such as the ladder's `--warmup-iters` run
  followed by the timed run, then uploaded a second copy of B while the first was
  still held. At alkane43 / cc-pVTZ over 4 cores (19.2 GB per core), the second
  upload failed with NRT_RESOURCE. The new `DFJK.close()` is called at the end of
  `run_scf` and after the canonical Fock build in `scf_df_mp2.py`.
- **DIIS history padded to a multiple of 16384 elements (trnsci/trnsci#115).** On Trn2 the
  `(space, n²) @ (n²,)` GEMV for the DIIS row did not finish compiling in 21 min at n = 1640
  (water40 / aug-cc-pVDZ; walrus `remat_optimization`). Two exclusive slots and two
  single-core runs timed out inside it. Padded with zeros to 2,703,360 elements, it
  compiles in 40 s. Dot products and the extrapolated Fock are unchanged.
- **`df_mp2` on a NeuronCore takes the blocked energy unless trntensor's row kernel fits (trnsci/trnsci#115).**
  Before, a B_ia under 20 GB always went to `trntensor.mp2_energy`. When the row kernel
  doesn't fit SBUF, that call runs aten einsums summed into an fp32 scalar. At C40H82 /
  aug-cc-pVDZ on one core it took 222 s, against 184 s for `mp2_energy_blocked`,
  and landed 3.8e-6 Eh off it. At alkane43 / cc-pVTZ it took 531 s against 258 s, 5.2e-6 Eh
  off. The blocked route sums per-pair partials in float64.
- **Streamed J/K: the default resident budget leaves room for chunks in flight (trnsci/trnsci#115).**
  If some chunks stream, the default per-device resident budget is now
  `DEVICE_RESIDENT_GB` minus (prefetch + 2) chunks: the uploads in flight plus one
  chunk of `df_exchange` working memory. Before, it was the full 20 GB, and a 24 GiB
  Trn2 core ran out of memory (NRT_RESOURCE) in the second SCF iteration in two cases:
  C40H82 / aug-cc-pVDZ on one core at 20 GB resident (16 GB ran), and
  alkane69 / cc-pVDZ (nocc 277) at 15.7 GB (13 GB converged in 6 iterations).
  Fully resident layouts (B fits the budget) are unchanged.
- **`df_store` row blocks no longer overflow on int32 `ao_loc` (trnsci/trnsci#115).**
  PySCF's `ao_loc` is int32, so the block-size test `3 · rows · naux · 8` wrapped
  past 2³¹ once one shell pushed a block from under `block_bytes` to over 2 GiB.
  That happens at cc-pVTZ, n_ao ≈ 2500. The test then passed when it should have
  stopped. At alkane43 / cc-pVTZ (n_ao 2522) the largest row block came out at 13.0 GB
  of float64 int3c2e, about 39 GB with its solve copies, against the 1 GiB budget,
  and the box build was among the processes OOM-killed. With Python ints the sizes give 495 blocks of
  ≤ 0.61 GB (previously 344).
- **Host float64 J/K over an fp32 store no longer raises at n_ao ≳ 2050 (trnsci/trnsci#115).**
  The canonical Fock in `scf_df_mp2.py` streams the fp32 store in float64 on the host.
  The store's 128-column chunks double to more than 2 GiB there, so `DFJK` re-split B
  under the device's 2 GiB bound. At n_ao 2522 not even 128 float64 columns fit, and
  `aux_chunk_width` raised. On the host the store's own chunks are now used as they
  are, since that bound applies only to the device matmul.
- **float64, integer and bool operands reached the FP32 NKI kernels (#83,
  trnsci/trnsci#35).** One dtype table (`KERNEL_DTYPES` in
  `trnsolver/nki/dispatch.py`) now lists what each kernel takes, and
  `_launch` (native and XLA) and the new `_simulate` (simulator) raise
  `TypeError` for anything else, so no kernel is reached with another dtype.
  The wrappers route first with one guard (`_kernel_dtype` /
  `_kernel_operands`), which applies the float64 policy above. Integer and
  bool input takes torch (which raises, as the pytorch backend does), or
  raises `NotImplementedError` under `TRNSOLVER_REQUIRE_NKI=1`. float16 and
  bfloat16 are cast to FP32 (lossless) and restored. Affected: every release
  with the kernels.

- **`cg` dropped the imaginary part of complex input (#100).** Its inner
  products were `float(u.dot(v))`: unconjugated, and cast to real, so a
  complex Hermitian positive definite system iterated on the wrong
  quantities and returned a wrong `x` (or ran to `maxiter`) with only a
  UserWarning. A complex `A` with a real `b` also lost `A`'s imaginary
  part. `cg` now uses conjugated inner products `r^H z`, `p^H A p`
  (accumulated in complex128 / float64) and promotes a real `b` to complex
  for a complex `A`. Real input is unchanged. Affected: every release
  through 0.21.0.
- **`eigh(method="jacobi")` raised on complex and 0×0 input; `solve_spd`
  raised on a batch of vector right-hand sides (#79).** Jacobi is real-only:
  complex Hermitian input (`NotImplementedError: "ge_cpu"`) now takes the
  default `eigh` path, as `torch.linalg.eigh` does. An n = 0 input (any
  batch) returns empty `w`, `V` instead of failing to reshape. `solve_spd`
  now reads B (*, n) with `B.shape == A.shape[:-1]` as a batch of vectors,
  following `torch.linalg.solve`, where it raised before. The one shape that
  already worked, last batch dim of A equal to n, keeps its old (*, n, k)
  reading. Affected: `eigh(method="jacobi")` 0.17.0 through 0.21.0;
  `solve_spd` every release through 0.21.0.
- **`cg` gave a wrong gradient with respect to `A`; `schur` detached
  silently; `gmres` backward raised (#76).** `cg` read its step sizes as
  Python floats, so autograd differentiated a fixed polynomial in `A`
  (relative error 0.55 at n = 5, 7.2 at n = 20). `cg` and `gmres` with a
  tensor `A` now differentiate implicitly: backward solves the adjoint
  system `A^H λ = ∂x` with the same solver, giving `∂b = λ` and
  `∂A = -λ x^H` (one extra solve per backward; double backward works).
  `gmres` with a callable `A` raises `RuntimeError` when `b` or `x0`
  requires grad. `schur` now raises `RuntimeError` when `A` requires grad
  in grad mode, instead of returning `Q` and `T` that contributed zero
  gradient. Affected: every release through 0.21.0.

## [0.21.0] — 2026-11-02

Validated on Trn2 (trn2.3xlarge, Neuron SDK 2.33.0, native TorchNeuron) — see trnsci/trnsci#35.

Headline: **correctness fixes — upgrade recommended.** Complex Hermitian and batched inputs used `.T` instead of `.mH` in `cholesky(upper)`, `solve_spd`, `inv_spd`, `inv_sqrt_spd`, `eigh_generalized`, `pinv` and `ssor` on every backend (#64); a real A with a complex B dropped its imaginary part (#66); `cg`/`gmres` returned `x0` for a zero or tiny b (#68); fp64 Householder `eigh` was wrong on device (#83); device matmuls now resolve lazy conjugates (aws-neuron-sdk#1455). New: `orthogonalizer` for near-singular overlaps (#72) and `occupied_subspace`, a Chebyshev-filtered subspace eigensolver for SCF (#78, #91).

### Fixed

- **`eigh` on the NKI Householder path: float64 input gave garbage, and n = 1
  returned `(1, 1)` eigenvalues** (silent, #83). The path runs under
  `TRNSOLVER_REQUIRE_NKI=1` or on a non-native NKI device. float64 matrices
  reached the fp32 kernels as is. On Trn2, n = 2 came back float32 with
  rel err ~1e17 and n = 12 raised a dtype mismatch. They now run in fp32 and
  return float64. n = 1 returned `(1, 1)` eigenvalues (0.4.0 through 0.20.0)
  and now returns `(1,)`. `eigh_generalized` inherited both. Found by the
  round-3 device harness on Trn2 (trnsci/trnsci#35).
- **Complex Hermitian and batched input gave wrong results with no error (#64).**
  `cholesky(upper=True)`, `solve_spd` (including `iterative_refinement=True`),
  `inv_spd`, `inv_sqrt_spd`, `eigh_generalized`, `eigh_randomized`, `pinv`
  and `ssor_preconditioner` now follow the conjugate transpose and per-matrix
  semantics of `torch.linalg`. Before, they used `.T`, which drops the
  conjugation and reverses batch dims; a batch of size n kept its shape.
  Relative error was 0.3–0.5 for complex input, and 0.4–2.5 or non-finite
  for a batch of size n. `pinv` used the first matrix's singular values as
  the cutoff for the whole batch and raised on empty input. Real (n, n)
  results are unchanged. Affected: every release through 0.20.0 (`pinv`
  since 0.5.0, `ssor_preconditioner` since 0.8.0). Complex input to
  `eigh_randomized` (eigenvalue error 1.35) now also stays off the real NKI
  matmul kernel.
  `eigh` sends complex and batched input (as from `eigh_generalized`) to
  aten instead of the real single-matrix NKI Householder path, which raised
  for them under `TRNSOLVER_REQUIRE_NKI=1` on a Neuron host.
  Every conjugate transpose that reaches a matmul or triangular solve, or is
  returned (`cholesky(upper=True)`), is materialized with `resolve_conj()`:
  on a Neuron device matmul ignores the lazy conj bit of a `.mH` view
  (aws-neuron/aws-neuron-sdk#1455), so `A.mH @ B` computed `A.mT @ B`.
- **`cg`/`gmres` returned `x0` (or zeros) with residual 0.0 for a zero or
  small-scale right-hand side (#68).** `b = 0` with an `x0` returned `x0`
  in place of the solution 0. Any `‖b‖ < 1e-15` returned without
  iterating, and `cg` stopped a small-scale problem before its first step
  (`|pAp| < 1e-30`). Now only `b == 0` short-circuits (to zeros), and `cg`
  stops on exact breakdown. `jacobi_preconditioner` scaled the columns of
  a block `r` of shape (n, k); it now scales rows. Affected: every
  release through 0.20.0 (`jacobi_preconditioner` since 0.2.0).
- **`lu` documented the wrong permutation convention (#71).** The docstring,
  API docs, quickstart and README said `P @ A = L @ U`; `lu` returns
  `A = P @ L @ U` (the `torch.linalg.lu` convention), which differs whenever
  the pivot permutation is not its own inverse. The docs now match; the
  returned values are unchanged. Affected docs: every release through 0.20.0.
- **A real matrix with a complex right-hand side dropped the imaginary part
  (#66).** `solve`, `solve_spd` and `eigh_generalized` cast B to A's dtype,
  so a complex B lost its imaginary part with only a UserWarning, and the
  result was real. A real A is now promoted to complex when B is complex.
  Real B is unchanged. Affected: 0.7.0–0.20.0. `eigh_generalized(A, None,
  X=X)` (new on main, #72) likewise promotes a real A for a complex X.


- **`TRNSOLVER_JACOBI_ONEZERO` is a kernel argument ([aws-neuron/aws-neuron-sdk#1454](https://github.com/aws-neuron/aws-neuron-sdk/issues/1454)).**
  `jacobi_sweeps_kernel` and `jacobi_block_kernel` read the `_ONEZERO`
  module global from their body, which the persistent NKI trace cache does
  not key on, so a process could run a trace made under the other setting.
  The flag is now their `onezero` argument (a static `int` on the
  `trnsolver::jacobi_sweeps` / `jacobi_block` ops; `dispatch._launch` takes
  `static=`). Both settings compute the same result; only the Tensor
  Engine pass count differs.

### Added

- **`occupied_subspace(F, k, guess=state)`: lowest-k eigensolver for SCF
  (#77).** Warm-started Chebyshev-filtered subspace iteration. Per pass,
  one NKI launch (`trnsolver/nki/subspace.py`) keeps F resident in SBUF,
  runs the degree-8 filter as Tensor Engine GEMMs, forms the correction
  E = Y - X X^T Y and the six Gram blocks of span[X, E]; the 2kb x 2kb
  Rayleigh-Ritz runs in float64 on the host. FP32 DF-RHF on the host
  reference filter converges in the same iterations as with a full `eigh`
  (water 10 / 10, benzene 11 / 10, H2 lattice 9 / 10, C10H22 16 / 16).
  `examples/scf_df_rhf.py --solver subspace`, `bench_scf.py --solver
  subspace`, `scripts/bench_occupied_subspace.py`. Simulator and MLIR
  verified (lnc = 1, 2). On Trn2 the `-m neuron` tests pass at LNC = 1
  and 2, with the trace cache on and off. Per call (2 passes) it takes
  13 / 16 / 44 ms at n = 250 / 490 / 970, against 3.8 / 12.6 / 68 ms for
  aten `eigh`. The host Rayleigh-Ritz dominates at n = 970. In DF-RHF it
  did not beat the full `eigh` in time to convergence at any measured
  size (docs/api/eigen.md).
- **`occupied_subspace`: a cheaper host Rayleigh-Ritz, the block update
  folded into the next launch, and adaptive passes instead of `refresh`
  (#85, #86).**
  - The Rayleigh-Ritz keeps only the lowest kb pairs. A well-conditioned
    Gram takes one Cholesky and one `eigh`: at n = 970 that is 14 ms per
    pass, against 16 ms.
  - Each launch after a call's first applies the previous update
    X = [X, E] Q on chip (`subspace_step_kernel`). Q arrives in the same
    copy as the filter scalars. `TRNSOLVER_SUBSPACE_FOLD=0` turns this
    off.
  - New defaults: `passes=6`, `rtol=0.05` (stop once the residual has
    dropped 20x), `tol="auto"` (30 ulp: return a converged block
    unchanged, so an FP32 energy test can see two equal energies) and
    `refresh=None`.
  - Per call (2 passes) on Trn2: 5.6 / 9.3 / 34 ms at n = 250 / 490 /
    970, against 7.8 / 12 / 40 ms before.
  - FP32 DF-RHF on Trn2 takes 11 / 14 / 15 / 18 iterations at n_ao =
    114 / 250 / 490 / 970, against 11 / 14 / 16 / 17 with a full `eigh`.
    That is 1.10x faster at 490, 3% slower at 970 and 15-21% slower at
    250 and below.
- **`orthogonalizer(S, method, lindep)` and `eigh_generalized(F, S, X=X)`:
  a tolerance for near-singular overlaps (#72, for #15).** `"symmetric"`
  (Loewdin S^-1/2, the default), `"canonical"` (keeps the eigenvalues of S
  above `lindep` x max, n x m X) and `"cholesky"` (pivoted Cholesky, no
  eigensolve, O(n m^2)). It returns `X` with X^H S X = I on the kept
  subspace and the kept `rank`. It is built once, in float64 on the host,
  for real or complex Hermitian S, batched, and differentiable.
  `eigh_generalized(F, S, X=X)` then needs only two GEMMs, an m x m `eigh`
  and a back-transform, in F's dtype and on F's device, and no Cholesky of
  S. `examples/scf_df_rhf.py` uses them (`--orth`, `--lindep`, and
  `pyscf:<name>@<basis>` systems for diffuse bases). The default results
  are unchanged: every current test system is far from the 1e-7 threshold,
  so `symmetric` is still S^-1/2, and its energies match the previous
  release to all printed digits (fp64 and fp32, h2-lattice, water, benzene,
  C10H22). With a diffuse basis, dropping the dependencies is what lets an
  FP32 SCF converge. benzene/aug-cc-pVTZ (n = 414): with three functions
  dropped, it converges in 23 iterations, and the float64 energy at its
  orbitals is 4.7e-6 Eh from PySCF. Plain S^-1/2, the Cholesky of S, or
  `cholesky` at 1e-7 do not converge in 80 iterations.
  C20H42/aug-cc-pVDZ (n = 838, two functions dropped) converges in FP32
  either way. In float64, dropping the two functions raises the energy by
  2.8e-5 Eh: lower `lindep` when that matters more than FP32 conditioning.
- **Guard against the NKI trace-cache closure bug ([aws-neuron/aws-neuron-sdk#1454](https://github.com/aws-neuron/aws-neuron-sdk/issues/1454),
  trnsci/trnsci#35).** `tests/test_trace_cache_safety.py` (CPU) finds every
  `@nki.jit` kernel and fails if its body, or a helper it calls, reads a
  closure variable or a module global that is not a constant expression
  (reviewed exceptions are allow-listed with a reason), and checks each
  kernel's `__closure__` at runtime against a stub `nki`.
- Tests: `conftest.py` no longer turns the NKI trace cache off. Neuron tests
  run with it on, as under `import torch_neuronx`, with a fresh
  `NKI_TRACE_CACHE_URL` directory per session (no stale editable-install
  traces). `NKI_ENABLE_TRACE_CACHE=0` still turns it off.
- README: known platform issue note for #1454.
- **DF-RHF example: J and K from trntensor's fused packed-integral kernels
  (trntensor#60).** `DFJK(fused=None)` (and `run_scf(jk_fused=...)`,
  `bench_scf.py --jk-k auto|fused|unpack`) builds K with
  `trntensor.df_exchange` and J with `trntensor.df_coulomb` on a `neuron`
  device when trntensor provides them. The packed integrals stay in one
  block per device and are never unpacked. Trn2, LNC=2, one logical core,
  time to convergence against the unpack + einsum + syrk path: C10H22
  352 -> 229 ms, C20H42 756 -> 587 ms, C40H82 9.68 -> 4.71 s (J/K stage
  365 -> 163 ms per iteration). At LNC=1, C40H82 runs in 7.7 s fused; the
  unpack path no longer fits there (12 GB per physical core). Older
  trntensor keeps the unpack path.

## [0.20.0] — 2026-10-31

Validated on Trn2 (trn2.3xlarge, Neuron SDK 2.33.0, native TorchNeuron) — see trnsci/trnsci#35.

Headline: opt-in per-core worker-process pool for batched Jacobi `eigh` (`TRNSOLVER_EIGH_POOL=proc`): 3.65× scaling on 4 cores, 1.75–2.0× faster than 8-thread CPU at n=64–128, B≥1024 (#57); host tensors now take the host-LAPACK cutover on TorchNeuron hosts (an n=64 call was 265 s, now 0.15 ms), and a DF-RHF SCF example built from the suite (#58).

### Added

- **DF-RHF SCF end to end on the trnsci libraries (#15).**
  `examples/scf_df_rhf.py` runs closed-shell density-fitted Hartree-Fock with
  the J/K build on packed three-centre integrals (`trnblas.gemv`/`syrk`,
  `trntensor.einsum`/`unpack_tril`), DIIS, and `trnsolver.eigh` (or
  `eigh_generalized`) per iteration, on the host or a NeuronCore. Systems: a
  synthetic s-Gaussian H2 lattice with closed-form integrals (no
  dependencies), or PySCF integrals for real molecules (water, benzene,
  C_kH_2k+2). `scripts/bench_scf.py` times each stage per iteration, CPU
  against device against float64, and one `eigh` at SCF sizes
  (`--eigh-only`). The float64 loop matches PySCF's DF-RHF energy to
  1e-11 Eh. On Trn2 (one logical core, host pinned to 2 CPUs), time to
  convergence is 9.5x (n_ao = 250), 38x (490) and 51x / 78x (970, packed /
  resident unpacked integrals) faster than the same loop on those 2 CPUs;
  below n_ao ~ 128 the device is slower. `eigh` (host LAPACK through aten)
  is the largest device stage up to n_ao = 250 (32-39%), J/K from 490 up
  (54%, then 72-83% at 970). Options: J/K split over NeuronCores
  (`neuron-jk<k>` modes; 1.5x on the J/K stage with 4 cores), resident
  unpacked integrals (`--jk-square`), and a GEMM-only purification solver
  (`--solver purify`; slower than the host `eigh` at every measured size,
  kept as the measured experiment).
  Tests: `tests/test_scf_df_rhf.py` (CPU).
- **Process-pool multi-core Jacobi `eigh`, opt-in (#29).**
  `TRNSOLVER_EIGH_POOL=proc` (with `TRNSOLVER_EIGH_CORES=<k>|auto`) solves a
  host batch on persistent worker processes, one per logical NeuronCore
  (`TRNSOLVER_EIGH_POOL_CORES`, else `NEURON_RT_VISIBLE_CORES`), instead of
  one host thread per core. Inputs go through per-worker shared-memory
  segments; workers write results straight into a shared output buffer
  that the returned tensors are views of, reused once the caller drops
  them. Workers start on the first call and stay up
  (`trnsolver.nki.eigh_pool.shutdown()` frees the cores); a failed pool
  shuts down and `eigh` falls back to one core. The calling process must
  not use the pool's cores itself, so device-resident input keeps the
  thread split. Trn2, n = 128, B = 4096, 8 host CPUs: 1 / 2 / 4 cores
  1182 / 607 / 324 ms (thread split 1227 / 763 / 531 ms; 8-thread
  batch-parallel LAPACK 655 ms). Default (unset) unchanged.
- `TRNSOLVER_JACOBI_SWEEPS_PER_LAUNCH=<k>`: the scalar kernel (padded
  n <= 32) runs its first sweeps k per launch (5-14% faster on Trn2 at
  n = 32). Default 1, unchanged.
- `scripts/bench_jacobi_multicore.py --modes pool`, and
  `scripts/probe_large_n_split.py`, the step-cost probe behind the
  single-matrix multi-core verdict in #29.

### Fixed

- **`eigh` of a host tensor on a TorchNeuron host no longer runs the NKI
  path (#15).** With the default backend, a CPU tensor skipped the #42
  cutover and drove the launch-bound NKI tridiagonalization through the
  device: 265 s for one n = 64 call on Trn2 (first call, with compiles),
  against 0.15 ms for LAPACK. Host inputs on the native path now take the
  cutover, i.e. host LAPACK. `TRNSOLVER_EIGH_NKI_MIN_N=0`,
  `TRNSOLVER_REQUIRE_NKI=1` and the simulator keep the kernel path.
- `examples/scf_eigen.py`: the closed-shell density is `P = 2 C_occ C_occ^T`
  (was `C_occ C_occ^T`, inconsistent with `F = H + J - K/2`), the energy is
  evaluated at the density the Fock matrix was built from, and the default
  tolerance is 1e-5 (1e-8 is below what fp32 resolves; the demo never
  converged).

## [0.19.0] — 2026-10-31

Validated on Trn2 (trn2.3xlarge, Neuron SDK 2.33.0, native TorchNeuron) — see trnsci/trnsci#35.

Headline: opt-in batched Jacobi `eigh` across logical NeuronCores (`TRNSOLVER_EIGH_CORES`): n=128, B=1024 drops from 310 to 152 ms on four cores (#54); corrects the v0.18.0 CPU-baseline headline.

### Added

- **Batched Jacobi `eigh` across NeuronCores, opt-in (#48).**
  `TRNSOLVER_EIGH_CORES=<k>|auto` splits a `method="jacobi"` batch (and the
  `method="auto"` Jacobi region) into whole-tile chunks, one per logical
  NeuronCore, each solved by its own host thread. `auto` uses every visible
  core while each keeps at least 512 / 256 / 128 matrices (padded n = 32 /
  64 / 128). The default (unset or 1) is the single-core path, unchanged.
  Chunks for other cores go through the host: direct core-to-core copies
  gave no speed-up. The first call for a split shape runs the chunks in
  turn, because NKI tracing (also inside aten ops) is not thread-safe; if
  the split fails, `eigh` falls back to one core. Trn2, n = 128, B = 1024,
  device input: 1 / 2 / 4 cores 309 / 202 / 127 ms (8 host CPUs);
  batch-parallel CPU LAPACK on 8 threads 159 ms.
- `scripts/bench_jacobi_multicore.py`: the 1 / 2 / 4-core, process-per-core
  and CPU (batched, and batch-parallel threads) measurements.

### Corrected

- **The v0.18.0 headline overstated the CPU comparison.** Its "1.5–2.2×
  faster than CPU LAPACK" compared against batched `torch.linalg.eigh`,
  which barely uses extra threads at these sizes. Splitting the batch
  across the same 2 threads is 1.6–5.8× faster. Against that baseline the
  single-core kernel at n = 128, B = 1024 is 310 vs 352 ms (1.13×), not
  321 vs 668 ms (#54).

### Fixed

- Native launches run on the input's NeuronCore (`neuron:k`) instead of
  always on the current device, and the Jacobi driver keeps its work on a
  NeuronCore-resident input's core.

## [0.18.0] — 2026-10-30

Validated on Trn2 (trn2.3xlarge, Neuron SDK 2.33.0, native TorchNeuron; LNC=1 and LNC=2) — see trnsci/trnsci#35.

Headline performance: block Jacobi kernel for 33 ≤ n ≤ 128 and a measured `eigh(method="auto")` region; inside it batched `eigh` on Trn2 is 1.5–2.2× faster than CPU LAPACK, e.g. 321 vs 668 ms at n=128, B=1024 (#52). *Corrected in the next release: that baseline is batched `torch.linalg.eigh`; against the batch split over the same threads the gain is about 1.13× (#54).*

### Added

- **Block Jacobi kernel for 33 <= n <= 128 (#48).** `eigh(method="jacobi")`
  on the native `neuron` device now runs `jacobi_block_kernel` (native op
  `trnsolver::jacobi_block`) for padded sizes 64 and 128. Columns form
  blocks of 8; per step, per tile, the Tensor Engine transposes Z^T, forms
  the Gram matrix, compacts each block pair's 16 x 16 Gram block, transposes
  the accumulated rotations into the circle-method block shuffle and applies
  them to [Z^T | V^T] as one matmul. The Vector Engine runs one-sided Jacobi
  on the 16 x 16 Gram blocks only (full round robin on a sweep's first step,
  the 8 cross-pair steps after that). Trn2, B = 1024, end to end: n = 64
  194 -> 75 ms, n = 128 1350 -> 321 ms (CPU LAPACK, 2 threads: 163 / 668 ms).
  `TRNSOLVER_JACOBI_BLOCK=0` restores the scalar kernel.
- **`eigh(method="auto")` picks the Jacobi kernel in a measured region
  (#48).** FP32 batches on the native `neuron` device with (n, B) in
  `eigen._JACOBI_AUTO_REGION` (n <= 32 with B >= 512, 33 <= n <= 64 with
  B >= 256, 65 <= n <= 128 with B >= 1024, n >= 96 with B >= 256, n = 128
  with B >= 64), where it beats the default aten cutover. Outside it the
  cutover is unchanged. `TRNSOLVER_EIGH_JACOBI_AUTO=off|n_min-n_max:B_min,...`
  overrides it.

### Changed

- Jacobi device driver: eigenvectors are returned with unit columns and the
  eigenvalues as Rayleigh quotients `v.z / v.v - sigma`; eigenvectors are
  reordered with one row `index_select` instead of `torch.gather` (102 ms ->
  2 ms on device at B = 1024, n = 128). The scalar kernel's partner
  permutation matmuls set `is_stationary_onezero`.

## [0.17.0] — 2026-10-30

Native TorchNeuron dispatch (Trn2/Trn3) alongside the PyTorch/XLA path (Trn1, maintenance); validated on Trn2 (trn2.3xlarge, Neuron SDK 2.33.0) — see trnsci/trnsci#35.

Headline performance: batched Jacobi `eigh(A, method="jacobi")` kernel on Trn2, 40.2 ms vs 60.5 ms for CPU LAPACK at n=32, B=1024 (#50); the native `eigh` cutover to `torch.linalg.eigh` below n=512 stays the default.

### Added

- **`eigh(A, method="jacobi")`: batched Jacobi eigensolver (#48).** Accepts
  `(n, n)` or `(..., n, n)`; `TRNSOLVER_EIGH_METHOD=jacobi` selects it when
  `method` is not given. Opt-in: the default `auto` dispatch, including the
  aten cutover for n < 512, is unchanged.
  - On the native `neuron` device (FP32, n <= 128) it runs the one-sided
    (Hestenes) Jacobi kernel in `trnsolver/nki/jacobi.py`: up to 128 tiles
    of 128 / n matrices each (512 matrices at n = 32) held in SBUF for a
    whole sweep, one launch per
    sweep, a convergence check after the expected sweep count (6-8 for
    random matrices), at most 15 sweeps. Native op `trnsolver::jacobi_sweeps`.
  - Each step uses the Tensor Engine as an exact partition permutation
    (the block-diagonal step permutation is the stationary operand, shared
    by every tile) and applies the n/2 rotations on the Vector Engine in the
    `X + K^T X` form, which keeps FP32 orthogonality at about 1e-6.
  - Elsewhere (CPU, FP64, the XLA lineage, n > 128) it runs the torch
    implementation in `trnsolver/_jacobi.py`: parallel-ordered two-sided
    Jacobi with each step as batched matmuls.
  - Tuning: `TRNSOLVER_JACOBI_GROUP` (tiles per launch) and
    `TRNSOLVER_JACOBI_CHAINS` (independent dependency chains per step).
  - Tests: `tests/test_jacobi.py` (schedules, layout, torch path and the
    device host driver against `torch.linalg.eigh` on CPU; kernel vs a torch
    model in the simulator; NKI 0.7 MLIR verify; `@pytest.mark.neuron`).
  - Bench: `scripts/bench_jacobi.py` (CPU LAPACK, torch-on-device, compiled,
    kernel).

- **Native PyTorch dispatch on TorchNeuron (#40, trnsci/trnsci#35).** On
  TorchNeuron (Neuron SDK 2.33+, `torch-neuronx` 2.14, PyTorch 2.14,
  Trn2/Trn3) every hardware NKI kernel is registered as a PyTorch custom op
  with `torch_neuronx.nki_op` and launched on `device="neuron"`, with no
  `torch_xla` import. Ops: `trnsolver::matvec`, `rank2_update`, `matmul`,
  `matmul_fp32out`, `apply_reflectors`. Kernel bodies are unchanged.
  - The dispatch path is detected on the first kernel launch: native when
    `torch_neuronx` exports `nki_op` and a `neuron` device is available, XLA
    when `torch_xla` is installed, otherwise none. The XLA path (Trn1) is
    unchanged: kernels run on `torch_xla.device()` followed by
    `torch_xla.sync()`, as before. The simulator path is unchanged.
  - The custom ops are registered lazily (`trnsolver/nki/_native.py` is
    imported only once the native path is selected), so CPU-only installs
    and the XLA lineage see no import-time side effects.
  - Every host wrapper (`_call_matvec`, `_call_rank2_update`, `_call_matmul`,
    `_call_matmul_fp32out`, `_call_apply_reflectors`) goes through one
    launch helper, `dispatch._launch`.
  - `TRNSCI_NKI_DISPATCH=auto|native|xla|cpu` forces the dispatch path (a
    suite-wide variable). Forcing an unavailable path raises.
  - `TRNSCI_XLA_DEPRECATION=1` makes the XLA path emit one
    `DeprecationWarning`. Off by default; the suite turns it on at
    TorchNeuron GA.
  - New `[torchneuron]` extra (`torch>=2.14`, `torch-neuronx>=2.14`,
    `nki>=0.6`); `[neuron]` stays the PyTorch/XLA lineage.
  - Tests: `conftest.py` sets `NKI_ENABLE_TRACE_CACHE=0` by default;
    CPU-runnable path-selection, routing and lazy-registration tests;
    `@pytest.mark.neuron` native-path tests (not yet run on hardware). The
    two `test_eigh_neuron.py` tests that call kernels on `torch_xla` tensors
    are skipped off the XLA path.

### Changed

- **Householder tridiagonalization keeps its scalar work on the host.**
  `_householder_tridiag` reads column k of the working matrix once per step
  and computes the norm, sign, `v`, `v·v`, `v·w` and `u` on CPU copies; only
  the working matrix and the two kernels stay on the device. The fixup of
  row and column k is two slice writes instead of four. The reflectors are
  accumulated on the host. This replaces about six device `.item()` syncs
  and several element writes per step. The algorithm is unchanged, and CPU
  and simulator results are bit-identical.
- **`gmres` keeps its Hessenberg matrix and least-squares solve on the
  host.** Every entry was already read back as a Python float; the Krylov
  basis stays on `b`'s device. Removes per-element device writes and a
  device `lstsq`. CPU results are bit-identical.
- **`schur` runs on a CPU copy of the input** and returns `Q`, `T` on the
  input's device, like the eigh QR iteration (#42). CPU inputs are
  unchanged.

## [0.16.0] — 2026-10-28

Validated on Trn2 (trn2.3xlarge, Neuron SDK 2.33.0, native TorchNeuron device) — see trnsci/trnsci#35.

### Fixed

- **`eigh` on the native `neuron` device uses `torch.linalg.eigh` below
  `TRNSOLVER_EIGH_NKI_MIN_N` (default 512).** On Trn2 the NKI path took
  0.4 s at n=16 and 21 s at n=128, against 0.4-1.1 ms for aten on the same
  device, and grew about 4x per doubling of n. It is launch-bound, not
  compute-bound. Tridiagonalization makes n-2 host-driven steps, each with
  two kernel launches, about six `.item()` reads and an XLA sync. The
  implicit-shift QR iteration then ran element by element on the input's
  device: O(n^2) Givens rotations, each with about 20 single-element reads,
  writes and column updates, so at ~0.2 ms per eager launch the QR stage
  dominated. Tensors on the `neuron` device with n below the threshold now
  go to `torch.linalg.eigh`, and the result stays on the input's device.
  `TRNSOLVER_EIGH_NKI_MIN_N=0` turns the cutover off, and
  `TRNSOLVER_REQUIRE_NKI=1` bypasses it, so the hardware suite still runs the
  kernels. Other devices, including CPU inputs with the NKI backend, are not
  affected. The NKI path is single-tile (n <= 128), so with the default every
  size it supports uses aten. Under `torch.compile` the cutover runs eagerly
  behind the same single graph break as the NKI path. (#42)
- **The NKI `eigh` path runs its QR iteration on CPU tensors.** `diag`,
  `subdiag` and the Givens accumulator are copied to the host before
  `_qr_iterate`, and the accumulator is moved back to the input's device
  before `apply_reflectors_kernel`. CPU inputs already took this path, so
  their results are unchanged. Device-resident inputs no longer pay one
  launch or sync per scalar. (#42)
- **`apply_reflectors_kernel` now compiles under NKI 0.7.0 / neuronx-cc 2.28
  (Trn2).** The kernel loaded all Householder vectors as an SBUF `V^T` and
  sliced row `V_T[k:k+1, :]` per step. That is a 1-partition access at
  partition k, and the newer verifier only allows those to start at partition
  0, 32, 64 or 96 (`'nisa.tensor_copy' op Expected 'src' partition start in
  {0, 32, 64, 96}`). This failed all 19 `TestEighNKI` hardware tests. Each
  vector is now loaded per step with `load_transpose2d(V_refs[:, k:k+1])`, so
  it lands at partition 0, the same idiom `matmul_kernel_sim` uses. The
  algorithm is unchanged and simulator output is bit-identical to the old
  kernel for n ∈ {4, 8, 16, 33, 64, 128}. (#40)
- **`benchmarks/bench_solver.py::TestEigh::test_eigh_nki` skips n > 128.**
  The NKI eigh path is single-tile, and `_householder_tridiag` raises
  `NotImplementedError` for n > 128, so the 256 and 512 cases failed on
  hardware rather than measuring anything. The PyTorch and torch baselines
  still run at every size.
- **`cholesky`, `solve`, `solve_spd`, `inv_spd` and `eigh_generalized` use
  only Neuron-lowerable ops under `torch.compile`.** On Trn2 there were two
  separate failures:
  - `torch.linalg.cholesky` and `torch.linalg.solve` decompose to a `*_ex`
    kernel followed by `aten._linalg_check_errors(info)`. That op only
    raises, and newer PyTorch wraps it in the `with_effects` higher-order op,
    which TorchNeuron's FxImporter does not implement (`BackendCompilerFailed`).
  - The Neuron backend has no lowering for `linalg_cholesky_ex` or
    `linalg_solve_ex` themselves.

  Inside a compiled region (`torch.compiler.is_compiling()`), real inputs now
  use traceable implementations built from elementwise ops, `where`, `mm`,
  `sqrt`, `argmax`, `gather` and `tril`/`triu`. Each is a static loop that
  unrolls at trace time, with no `.item()`:
  - `_cholesky_traceable`: right-looking column Cholesky that reads only the
    lower triangle, like `potrf`.
  - `_solve_lu_traceable`: Gaussian elimination with partial pivoting on
    `[A | B]`. It picks the same pivot as `getrf` (`argmax |a_ik|`) and swaps
    rows with a `gather` permutation.
  - `_solve_triangular_traceable`: forward and back substitution, used by
    `solve_spd` in place of `torch.linalg.solve_triangular`.

  Compiled results match eager to about 1e-6 in fp32 and 1e-13 in fp64 at
  n = 128. Under `torch.compile`, a non-SPD or singular input yields NaN or
  inf instead of raising. Eager calls and complex inputs are unchanged. (#41)
- **`qr` traces to StableHLO-lowerable ops under `torch.compile`.**
  `aten.linalg_qr` has no StableHLO lowering on Neuron. When compiling, real
  inputs now use `_householder_qr`, a reduced Householder QR made of
  elementwise ops, `where` masks, `mm` and `triu`. It has no `.item()`, no
  data-dependent control flow and no in-place slice assignment, and its
  static column loop unrolls at trace time. It uses LAPACK's sign convention
  (`R[k, k] = -sign(A[k, k]) * ||A[k:, k]||`, and the reflector is skipped
  when the sub-column is already zero), so Q and R match `torch.linalg.qr` to
  rounding. Supports batch dimensions. Eager calls and complex inputs still
  use `torch.linalg.qr`. (#41)
- **`eigh` (NKI path), `cg`, `gmres` and `gmres_ir` are documented as
  eager-only and wrapped in `torch.compiler.disable`.** Their convergence and
  deflation logic is data-dependent Python control flow on `.item()` scalars,
  and they return Python numbers. Under `torch.compile` this split the graph
  into many pieces (26 graph breaks for `eigh` at n=128, 4 for `cg`). They now
  run eagerly behind one graph break, and `fullgraph=True` raises a clear
  `Unsupported` error. The algorithms are unchanged. (#41)

### Added

- **`tests/test_compile.py`**: CPU checks with `torch.compile(backend="aot_eager",
  fullgraph=True)`:
  - `cholesky`, `solve` (including a case that needs pivoting and a vector
    right-hand side), `solve_spd`, `inv_spd` and `qr` trace with zero graph
    breaks and match eager in fp32 and fp64.
  - The traced aten graph contains none of `_linalg_check_errors`,
    `linalg_cholesky_ex`, `linalg_solve_ex`, `linalg_solve_triangular`,
    `linalg_lu` or `linalg_qr`.
  - Eager `cholesky` and `solve` still raise `LinAlgError`.
  - The traceable kernels match LAPACK in fp64, including batches, pivoting
    and zero columns.
  - `cg` falls back to eager. With `fullgraph=True` it raises `Unsupported`
    on torch 2.11 and `UserError` on 2.14.

- **`tests/test_nki_compile.py`** (marker `nki_simulator`): runs the NKI
  frontend (trace → MLIR → `verify()`) on CPU for every `@nki.jit` kernel at
  n ∈ {8, 16, 32, 128} for both trn1 and trn2. `nki.simulate` does not run
  the MLIR verifier, so this catches hardware-only lowering errors like #40
  without a Neuron device. Needs `nki`, but not `neuronx-cc`.

## [0.15.0] — 2026-04-22

### Added

- **`gmres_ir(A, b, tol=1e-10, max_outer=5, inner_tol=1e-1, inner_maxiter=50, inner_restart=20)`**
  — GMRES with iterative refinement for general (non-symmetric) Ax = b. Implements
  the Carson–Higham two-precision framework, extending the `solve_spd` iterative
  refinement path (Cholesky, SPD only, one correction step) to GMRES + multiple outer
  iterations over any invertible A.

  Algorithm: compute FP32 LU(A) once; outer loop computes the FP64 residual
  r = b − Ax, then solves the left-preconditioned correction system
  (U⁻¹ L⁻¹ Pᵀ A) δx = U⁻¹ L⁻¹ Pᵀ r via the existing `gmres` callable interface,
  and accumulates x += δx. When the FP32 LU is accurate, the preconditioned
  system is near-identity and the inner GMRES converges in very few steps.

  Precision tiers:
  - **Factorization:** FP32 LU via `torch.linalg.lu` (once, reused per outer step)
  - **Inner GMRES:** FP32 Krylov vectors and modified Gram-Schmidt
  - **Outer residual:** FP64 — captures errors below FP32 machine epsilon
  - **Correction solve:** FP32 triangular solves reusing stored L, U
  - **Reliable for:** cond(A) ≲ 1/eps32 ≈ 1e7

  Returns `(x, total_inner, residual)` where `total_inner` is the total GMRES
  matvec count across all outer steps and `residual` is the final FP64 relative
  residual. BF16/FP16 inputs upcast to FP32 via `_to_fp32`; output restored.

  **Honest non-fits and deferred work:**
  - **BF16 inner path deferred (v0.16.0).** The inner matvec A@v could use
    `matmul_kernel_fp32out` (BF16 Tensor Engine → FP32 PSUM, Principle 1) for
    50–100× throughput. However, Gram-Schmidt dot products need SR (Principle 3,
    Connolly–Higham–Mary 2021) for BF16 stability at n ≥ ~300. Deferred until
    `trnrand` SR lands.
  - **Single-RHS only.** Block RHS (n × k) via column iteration is v0.16.0.
  - **Callable A not supported.** LU requires a concrete matrix; raises `TypeError`
    for callable matvec operators. Use `gmres` directly for matrix-free problems.

## [0.14.0] — 2026-04-21

### Added

- **`matmul_kernel_fp32out(A, V)` and `matmul_kernel_fp32out_sim(A, V)`** in
  `trnsolver.nki.dispatch`. Tensor Engine C = A @ V with FP32 output regardless
  of input dtype. A and V are BF16; nc_matmul accumulates BF16 products to FP32
  via PSUM at no extra cost (Principle 1: PSUM as free FP32 accumulator). The
  result is stored as FP32 — unlike `matmul_kernel`, which downcasts the PSUM
  result back to A.dtype and would discard the accumulated FP32 precision.

  `matmul_kernel_fp32out_sim` is the simulator-safe Vector Engine variant (same
  interface, FP32 output; receives FP32-upcast arrays since numpy has no BF16 dtype).

- **`_call_matmul_fp32out(A, V)`** dispatch helper in `trnsolver.eigen`. Casts
  A and V to BF16 for the Tensor Engine, calls `matmul_kernel_fp32out` on hardware
  (or `matmul_kernel_fp32out_sim` on the simulator with FP32-upcast numpy), and
  returns a FP32 result tensor on `orig_device`. Falls back to
  `torch.matmul(A.float(), V.float())` when NKI is unavailable or n/k > 128.

### Changed

- **`eigh_randomized`** now uses the BF16-native sketch path when A is BF16 and
  the NKI backend is active (`_use_nki()` returns True). Instead of upcasting A to
  FP32, it keeps A in BF16 and routes the sketch (A @ Ω), power-iteration, and
  projection (A @ Q) through `_call_matmul_fp32out`. All post-sketch operations
  (QR of Y, eigh of the small ℓ×ℓ B matrix, eigenvector lift) run in FP32.
  Output is restored to BF16 via `_restore`. On CPU/non-NKI hosts the original
  _to_fp32 upcast path is used unchanged.

  The BF16-native path delivers the 50–100× BF16 throughput on the Tensor Engine
  while maintaining FP32-quality accumulation in the sketch — the exact scenario
  identified in the trnsci technical brief (Principle 1). This is the correctness
  baseline; profiling vs cuSOLVER on vintage-matched hardware is tracked separately.

## [0.13.0] — 2026-04-21

### Added

- **`eigh_randomized(A, k, *, oversampling=10, n_iter=0, seed=None)`** — Randomized
  symmetric eigensolver implementing the Nakatsukasa–Tropp sketch-and-Rayleigh-Ritz
  (sRR) algorithm (SIAM SIMAX 45(2), 2024). Returns the k eigenvalues of largest
  absolute magnitude and their corresponding eigenvectors. Complexity O(n²k) vs
  `eigh`'s O(n³), with 50–100× speedup potential at BF16 on Trainium once the
  native BF16 sketch path lands (v0.14.0 target).

  Algorithm: sketch Ω ∈ R^{n×(k+p)} ~ N(0,1); Y = A@Ω; optional power iteration
  (A@Q each round with re-orthogonalization); Q = orth(Y); B = Q^T A Q (small
  (k+p)×(k+p) matrix); exact eigh(B); select k eigenvalues of largest |value|; lift
  V_k = Q @ V_small. Output eigenvalues are Rayleigh quotients sorted ascending.

  - `_call_matmul` shape guard extended to also short-circuit when `_use_nki()` is
    False, making it safe for callers such as `eigh_randomized` that call it
    unconditionally on arbitrary-size inputs (previously only dimension bounds were
    checked; non-NKI hardware would attempt `import torch_neuronx`).
  - Optional `trnrand` import for the sketch matrix Ω (NKI-accelerated Philox RNG);
    falls back to `torch.randn` when `trnrand` is not installed.
  - `seed` parameter enables reproducible runs; `None` = unseeded.

  **Note:** Targets eigenvalues of largest magnitude, not smallest. For SCF's
  k occupied orbitals (k smallest eigenvalues), use `eigh`. v0.14.0 will add a
  native BF16 sketch path (BF16 A → FP32 PSUM via `nc_matmul`, Principle 1).

### Changed

- `_call_matmul` dispatch helper now short-circuits with `torch.matmul` when
  `_use_nki()` is False (in addition to the existing n > 128 / k > 128 dimension
  guards). This is a pure correctness fix for CPU-only environments; NKI-hardware
  behavior is unchanged.

## [0.12.0] — 2026-04-21

### Added

- **`apply_reflectors_kernel(V_refs, Q_in)`** in `trnsolver.nki.dispatch`. Fused
  Householder reflector application: applies n-2 reflectors to Q in a single NKI
  dispatch instead of the previous host-driven Python loop (n-2 iterations of
  `Q ← Q − 2 v (vᵀQ)` via `torch.outer`). Eliminates n-2 iterations of O(n²)
  PyTorch calls for the eigenvector assembly step of `eigh`, replacing them with
  one Vector Engine kernel resident entirely in SBUF.

  SBUF layout: the kernel maintains Q^T in SBUF so the critical reduction
  `p[j] = Σᵢ vₖ[i]·Q[i,j]` becomes a free-dim sum (axis=1, supported by NKI
  0.3.0) rather than a partition-dim sum (axis=0, unsupported). V_refs is loaded
  transposed (V_T[k, i] = vₖ[i]) enabling static row-slice access within the
  compile-time-unrolled `nl.affine_range` loop. The kernel returns Q^T;
  `_call_apply_reflectors` transposes back before returning to
  `_householder_qr_eigh`.

  All ops are Vector Engine (`load_transpose2d`, `broadcast_to`, `multiply`,
  `sum(axis=1)`) — the kernel is simulator-safe with no separate `_sim` variant;
  `apply_reflectors_kernel_sim = apply_reflectors_kernel`.

- **`_call_apply_reflectors(V_refs, Q)`** dispatch helper in `trnsolver.eigen`.
  Routes to `apply_reflectors_kernel` (hardware) or `apply_reflectors_kernel_sim`
  (simulator), handling the CPU→XLA→CPU round-trip and result transpose.

### Changed

- `_householder_qr_eigh` in `trnsolver.eigen` now routes the eigenvector assembly
  step through `_call_apply_reflectors` (NKI) instead of the host-only
  `_apply_reflectors` loop.

## [0.11.0] — 2026-04-21

### Added

- **`matmul_kernel(A, V)` and `matmul_kernel_sim(A, V)`** in
  `trnsolver.nki.dispatch`. Tensor Engine matrix-matrix product C = A @ V via
  `nisa.nc_matmul` (hardware) and a Vector Engine per-column broadcast+sum loop
  (simulator). The hardware kernel uses A^T as the SBUF stationary operand and V
  as the moving operand (shape (n, k)), satisfying the NKI 0.3.0 free-dim
  constraint (free_dim = k > 1) that blocked the earlier vector matvec attempt
  (#36). The simulator kernel (`matmul_kernel_sim`) handles `TRNSOLVER_USE_SIMULATOR=1`
  because `nki.simulate` strips the `nc_matmul` stationary operand and cannot
  route the hardware kernel. Closes #36.

- **`_call_matmul(A, V)`** dispatch helper in `trnsolver.eigen`. Routes to
  `matmul_kernel` (hardware) or `matmul_kernel_sim` (simulator), handling the
  full CPU→XLA→CPU device round-trip and `torch_xla.sync()` for NEFF cache
  reuse.

- **Rayleigh-Ritz refinement on NKI** (`trnsolver.eigen._householder_qr_eigh`).
  The three GEMMs in the post-tridiagonalization subspace rotation step
  (`A@V`, `V.T@AV`, `V@Q_corr`) now route through `_call_matmul` on the Tensor
  Engine instead of PyTorch on CPU. This is the largest previously-unaccelerated
  hot path in the NKI `eigh` call at n=128.

## [0.10.0] — 2026-04-18

### Added

- **`schur(A, tol=1e-10)`** in `trnsolver.factor`. Schur decomposition returns
  `(Q, T)` with `A = Q @ T @ Q.T`. T is quasi-upper triangular — upper triangular
  with possible 2×2 blocks on the diagonal for complex-conjugate eigenvalue pairs
  of real A; for symmetric A all diagonal blocks are 1×1 (T is the eigenvalue
  matrix). Implemented via (1) upper Hessenberg reduction with successive Householder
  reflectors accumulated into Q, then (2) Francis implicit double-shift QR with
  deflation until the active window is exhausted. Host-only (no NKI dispatch);
  BF16/FP16 inputs promoted to FP32 via the standard `_to_fp32`/`_restore` shim.
  This closes the last item in the Factorizations "Deferred" column of the API table.

## [0.9.0] — 2026-04-17

### Added

- **`svd(A, full_matrices=False)`** in `trnsolver.factor`. Singular Value
  Decomposition: returns `(U, s, Vh)` with `A = U @ diag(s) @ Vh`. Default
  `full_matrices=False` returns the economy/thin decomposition (U is m×k,
  Vh is k×n where k = min(m, n)), matching the convention used internally by
  `pinv`. BF16/FP16 inputs are promoted to FP32 via the standard
  `_to_fp32`/`_restore` shim. This closes the `svd` item from the Factorizations
  row of the API table; the NKI-Jacobi SVD backend is a future Phase 3 perf
  upgrade tracked in #28.

## [0.8.0] — 2026-04-17

### Added

- **`ssor_preconditioner(A, omega=1.0)`** in `trnsolver.iterative`. SSOR
  (Symmetric Successive Over-Relaxation) preconditioner for symmetric positive
  definite A. Applies M^{-1} r via three steps: (1) forward triangular solve
  (D + ω L) t = r, (2) diagonal scaling v = ω(2-ω) diag(A) ⊙ t, (3) backward
  triangular solve (D + ω L^T) z = v. At ω = 1 this reduces to the symmetric
  Gauss-Seidel step. M_SSOR is SPD when A is SPD and ω ∈ (0, 2), so it is safe
  as a CG preconditioner. SSOR outperforms scalar Jacobi on matrices with
  off-diagonal coupling (1D Laplacian, FEM stiffness, density-fitting metrics).
  BF16/FP16 inputs are promoted to FP32 in both the factory and the returned
  closure (consistent with the dtype-promotion pattern in #19). Adds the final
  preconditioner item from the Phase 3 tracker (#28); SSOR benchmark added to
  `benchmarks/bench_solver.py`.

## [0.7.0] — 2026-04-17

### Added

- **BF16/FP16 dtype support across the public API** (#19). All entry points
  (`cholesky`, `lu`, `qr`, `solve`, `solve_spd`, `inv_spd`, `pinv`,
  `inv_sqrt_spd`, `inv_sqrt_spd_ns`, `eigh`, `eigh_generalized`, `cg`,
  `gmres`, `block_jacobi_preconditioner`) now accept `torch.bfloat16` and
  `torch.float16` inputs. A thin promotion shim (`_to_fp32` / `_restore` in
  `factor.py`) upcasts BF16/FP16 to FP32 at each public API boundary,
  runs the existing FP32 computation path unchanged, and downcasts the
  output back to the original dtype before returning. FP32/FP64 inputs
  pass through with zero overhead. `block_jacobi_preconditioner` upcasts
  during factory (block Cholesky in FP32), and the returned closure
  upcasts its residual argument and restores the output dtype.
  New test module `tests/test_dtype.py` exercises every covered entry
  point with both BF16 and FP16 via `pytest.mark.parametrize`. Closes #19.

## [0.6.0] — 2026-04-17

### Changed

- **`eigh` subspace rotation refinement** (#31). After the Householder-QR
  eigenvector assembly, one Rayleigh-Ritz step is now applied: compute
  H = V^T A V (reusing the already-calculated AV), call
  `torch.linalg.eigh(H)`, and rotate V by the resulting eigenvectors
  Q_corr. This reduces `||AV - V diag(w)||_F / (n||A||_F)` by 1–2 orders
  of magnitude for n ≥ 64 (from ~1e-4 to < 1e-5), and re-orthogonalises
  V implicitly via the eigh call. No API change; always-on.
  Supersedes the scalar Rayleigh-quotient pass added in v0.5.0 (same cost,
  strictly better result). Closes #31.

- **`solve_spd(A, B, iterative_refinement=False)`** gains an
  `iterative_refinement` keyword (#32). When `True`, the residual
  R = B − A X is computed in FP64 (mixed-precision), cast back to the
  input dtype, and a second Cholesky solve produces a correction dX.
  Reliably reduces the residual norm for SPD systems with cond(A) up to
  ~1/eps32 ≈ 1e7. Cost: one extra matvec + two triangular solves.
  Default is `False` (backward-compatible). Closes #32.

## [0.5.0] — 2026-04-17

### Added

- **`block_jacobi_preconditioner(A, block_size=16)`** in `trnsolver.iterative`
  (#16). Cholesky-factorizes each diagonal block of size `block_size`
  independently; applying the preconditioner solves the block-diagonal system
  exactly via `torch.cholesky_solve`. More effective than scalar Jacobi for
  matrices with localized coupling (FEM stiffness, density-fitting metric).
  `block_size=n` reduces to a full Cholesky preconditioner (exact solve).
  `block_size=1` is numerically equivalent to `jacobi_preconditioner`.
  Per-block Cholesky solves are independent and map naturally to
  NeuronCore-parallel execution. Closes #16 (block-Jacobi item; IC0
  degenerates to full Cholesky for dense matrices and is not added; SSOR
  deferred to v0.6.0).

- **`pinv(A, rcond=None)`** in `trnsolver.factor` (#22). Moore-Penrose
  pseudoinverse via truncated SVD: `U, s, Vh = svd(A, full_matrices=False)`;
  singular values ≤ `rcond * s[0]` are zeroed. Default `rcond = eps *
  max(m, n)` matches numpy/scipy. Handles real and complex inputs via `.mH`
  (conjugate transpose). Closes #22 (pinv item; schur decomposition requires a
  full implicit-shift QR implementation and is deferred to Phase 3).

### Changed

- **`inv_sqrt_spd_ns` uses `trnblas.gemm`** for the three O(n³) GEMMs in the
  Newton-Schulz loop (`Z@Y`, `Y@T`, `T@Z`, convergence `Y@Z`) when trnblas is
  installed (#14, #25). `trnblas.gemm` dispatches to the blocked NKI GEMM
  kernel on Trainium; falls back to `torch.matmul` otherwise. The O(n²)
  scalar combination `T = 1.5I − 0.5(Z@Y)` stays host-side (no systolic
  advantage). Closes #14.

- **CG and GMRES inner products promoted to FP64** (#27). `torch.dot(r, z)`
  calls in `cg()` (lines 76, 80, 94) and the Modified Gram-Schmidt inner
  products in `gmres()` now cast operands to `torch.float64` before the dot,
  returning a Python float. Working tensors remain FP32; only the scalar
  accumulations gain double precision. Equivalent to Kahan compensation for
  FP32 inputs without a per-element Python loop. Closes #27 (Kahan item).

- **Rayleigh-quotient eigenvalue refinement** in `_householder_qr_eigh` (#27).
  After assembling eigenvectors V from Householder reflectors + Givens
  rotations, one pass `w = (V * (A @ V)).sum(dim=0)` replaces the QR-iteration
  eigenvalue estimates with Rayleigh quotients. These are quadratically
  convergent from the eigenvector approximation and correct FP32 rounding
  drift that accumulates in the tridiagonal QR iteration at n ≥ 64.
  No API change; no extra allocation (element-wise multiply avoids n×n
  intermediate). Closes #27 (refinement item).

## [0.4.1] — 2026-04-17

### Changed

- **`eigh_generalized` triangular solves use `trnblas.trsm`** when trnblas is
  installed (#11). `trnblas.trsm` dispatches to a blocked NKI GEMM path on
  Trainium; falls back to `torch.linalg.solve_triangular` on CPU or when
  trnblas is absent. The inner `eigh` call already dispatches to NKI, so
  this closes the last remaining PyTorch-only step in the NKI generalized
  eigensolver path. Validated on trn1.2xlarge: `test_eigh_generalized` passes
  (n=16, rtol=1e-2) with trnblas installed. Closes #11.

- **`matvec_kernel` Tensor Engine attempt reverted** (#36). `nisa.nc_matmul`
  requires the `moving` operand's free dimension to meet a minimum tile width
  that a (n, 1) vector (free_dim=1) does not satisfy. The neuronxcc-2.24
  compiler and the NKI 0.3.0 simulator both reject the call with
  "nc_matmul() missing value for required argument 'moving'". Kernel reverts
  to the Vector-Engine broadcast+sum idiom validated in v0.4.0. The
  `matvec_kernel_sim` alias is retained for dispatch clarity.
  Tensor Engine matvec is deferred until the SDK documents the minimum
  free-dim constraint or the algorithm batches multiple vectors per call.
  Investigation recorded in #36.

- **Hardware re-validated** on trn1.2xlarge (NKI 0.3.0 / neuronxcc 2.24):
  14/14 `@pytest.mark.neuron` tests pass in 36 s wall-clock. Includes
  `test_eigh_generalized` with trnblas TRSM path. Closes #11. Closes #36
  (matvec investigation complete; Vector Engine path retained).

## [0.4.0] — 2026-04-16

### Changed

- **`eigh` switches from classical Jacobi to Householder-QR** on the NKI
  path (#38 option B). Two-stage algorithm: stage 1 is Householder
  tridiagonalization via `matvec_kernel` + `rank2_update_kernel` NKI
  kernels (Vector-Engine for now; Tensor-Engine refactor tracked in #36);
  stage 2 is pure-host implicit-shift QR with deflation. Eigenvectors are
  assembled from stored Householder reflectors + accumulated Givens
  rotations. Simulator regression at rtol=1e-3 matches
  `torch.linalg.eigh`. Closes #9, #10, #38.
- Deleted the Jacobi-era code: `rotate_pairs_kernel`, `_jacobi_eigh_nki`,
  `_call_rotate_pairs`, `_rotation_angles_strided`,
  `_diag_block_fixup_strided`, `trnsolver/_brent_luk.py`. Kept as a
  post-mortem on #9 for architectural record.
- `tests/test_jacobi_neuron.py` renamed to `tests/test_eigh_neuron.py`;
  class `TestJacobiEighNKI` → `TestEighNKI`. Tests are algorithm-agnostic
  (they only call the public `trnsolver.eigh`).

- **NKI namespace migration: `neuronxcc.nki.*` → `nki.*`** (Neuron SDK 2.29 /
  NKI 0.3.0 Stable). `trnsolver/nki/dispatch.py` and `trnsolver/eigen.py`
  import from the canonical top-level `nki` package. Legacy shim not used.
- `[neuron]` extra restored with `nki>=0.3.0`, `neuronxcc>=2.24`,
  `torch-neuronx>=2.9`. These packages ship pre-installed on the Deep
  Learning AMI Neuron venv; the extra is for hosts that need the simulator
  path outside the DLAMI (ubuntu-latest CI runners).
- Pytest marker renamed `simulator` → `nki_simulator` to match suite
  convention. CI job renamed `test-simulator` → `nki-simulator`.
- Test file renamed `tests/test_jacobi_simulator.py` → `tests/test_nki_sim.py`
  and reworked to exercise the **public API** (`trnsolver.eigh`) under
  `TRNSOLVER_USE_SIMULATOR=1`, rather than calling the kernel directly.
  Catches integration bugs in dispatch + host driver, not just kernel-local
  issues.

### Added

- `TRNSOLVER_USE_SIMULATOR=1` env var: dispatch bypasses `torch_xla` and
  routes `rotate_pairs_kernel` through `nki.simulate(kernel)(np_args)` on
  CPU. Seconds-per-iteration feedback for kernel development without AWS
  cost.
- `trnsolver.nki._use_simulator()` helper exported alongside `_use_nki()`.
- `scripts/run_simulator_tests.sh` — SSM runner mirroring
  `run_neuron_tests.sh` but with `TRNSOLVER_USE_SIMULATOR=1` set.
- `docs/developing_kernels.md` — kernel-author guide: three dispatch
  modes, simulator workflow, CI gate matrix, architecture-first reminder.
- `docs/api/nki.md`: env-var table now documents
  `TRNSOLVER_USE_SIMULATOR`.

Closes #39.

### Fixed

- **`torch_xla.sync()` after each `rank2_update_kernel` call** in
  `_householder_tridiag`. Without the barrier, `A_work` (the kernel output)
  carried a growing XLA computation history into the next loop iteration,
  causing a unique traced graph — and a fresh NEFF compile — on every
  Householder step. With the barrier, each `_call_matvec` sees a concrete
  leaf tensor and reuses the cached NEFF. Also resolved the NCC_IDEL901
  delinearization compiler crash that appeared on the 30th+ compilation.
  Exposed by hardware run; simulator was unaffected (numpy path, no XLA).
  Closes #12.

- **Hardware validated** on trn1.2xlarge (NKI 0.3.0 / neuronxcc 2.24):
  14/14 `@pytest.mark.neuron` tests pass in 41 s wall-clock.
  Eigenvalue rtol=1e-3 holds for n ∈ {4, 8, 16, 32, 64, 128}. Closes #26.

## [0.3.0] — 2026-04-12

### Added

- `inv_sqrt_spd_ns(A)` — Newton-Schulz iteration for `A^{-1/2}`. All-GEMM,
  returns `(X, iters, residual)`. Progress on #14 (NKI-GEMM backend swap
  lands when trnblas GEMM validates on hardware).
- scipy.linalg baselines (eigh, cholesky, cho_solve) in
  `benchmarks/bench_solver.py` for LAPACK comparison. Progress on #13.
- `benchmarks/bench_cuda.py` — CUDA / cuSOLVER benchmarks, auto-skipped
  when no GPU is available. Vintage-matched methodology (trn1 ↔ A10G,
  trn2 ↔ H100). Progress on #13.
- `infra/terraform/gpu.tf` — opt-in GPU CI instance (default `g5.xlarge`
  A10G, vintage peer of trn1; `p5.4xlarge` for trn2 via override).
  Disabled by default via `enable_gpu_ci = false`.
- `scripts/run_cuda_tests.sh` — SSM-based runner mirroring
  `run_neuron_tests.sh` for the GPU box.

### Changed

- `docs/benchmarks.md` rewritten with vintage-matching methodology and
  real CPU numbers; `docs/aws_setup.md` documents the GPU instance and
  H100 opt-in.
- CI: bumped to `actions/checkout@v6` and `actions/setup-python@v6`
  (Node.js 24 runtime); standalone Deploy Docs workflow removed — docs
  are served from trnsci.dev.
- `pyproject.toml` normalized across the trnsci suite; added
  `Documentation` URL pointing to `trnsci.dev/trnsolver/`.

## [0.2.0] — 2026-04-12

### Added

- `jacobi_preconditioner(A)` in `trnsolver.iterative` — diagonal preconditioner
  callable for `cg`. Partial progress on #16.
- Benchmark suite `benchmarks/bench_solver.py` covering eigh, factorizations,
  solve, CG (with/without Jacobi preconditioner), and GMRES. Closes #8.
- Status badges in README (CI, PyPI, Python versions, license, docs). Closes #4.
- Manual Neuron hardware CI workflow (`.github/workflows/neuron.yml`) —
  `workflow_dispatch`-only, OIDC-based, wraps `scripts/run_neuron_tests.sh`.
  Closes #5.

### Changed

- `cg(A, b, M=...)` tensor preconditioner is now applied as `M @ r` (already-
  inverted operator), not `inv(M) @ r` recomputed every iteration.
- Repository transferred from `scttfrdmn/trnsolver` to `trnsci/trnsolver`.
  Hardcoded URLs updated across docs, pyproject, terraform, and CI.

## [0.1.1] — 2026-04-12

### Changed

- Bumped `neuronxcc` floor from `>=2.15` to `>=2.24` to unify with the
  rest of the trnsci suite. `torch-neuronx` floor bumped to `>=2.9`.

## [0.1.0] - 2026-04-11

### Added

- Initial scaffold of `trnsolver` — linear solvers and eigendecomposition
  for AWS Trainium via NKI. Third sibling in the `trn-*` suite alongside
  `trnblas` and `trnfft`.
- Eigenvalue API: `eigh` (symmetric), `eigh_generalized` (Cholesky reduction
  for `Ax = λBx`).
- Factorizations: `cholesky`, `lu`, `qr`, `solve`, `solve_spd`, `inv_spd`,
  `inv_sqrt_spd`.
- Iterative solvers: `cg`, `gmres`.
- NKI Jacobi rotation kernel scaffold in `trnsolver/nki/dispatch.py` with
  auto/pytorch/nki backend selection. PyTorch fallback active until
  on-hardware validation lands.
- SCF demo (`examples/scf_eigen.py`) for the quantum-chemistry use case:
  build Fock → solve `FC = SCε` → density → convergence loop.
- pytest test suite covering eigen, factorization, and iterative solvers
  on CPU.
- mkdocs-material site, GitHub Actions CI/docs/publish workflows, Terraform
  module for the Neuron CI instance, and `scripts/run_neuron_tests.sh`
  SSM-driven hardware test runner — all mirroring the trnblas/trnfft layout.
