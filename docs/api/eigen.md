# Eigensolvers

## `eigh(A, tol=1e-10, *, method=None)`

Symmetric eigendecomposition `A = V Λ Vᵀ` for real symmetric `A`. Returns `(eigenvalues, eigenvectors)` with eigenvalues in ascending order.

`method=None` reads `TRNSOLVER_EIGH_METHOD` (default `auto`).

- `auto`: on the native `neuron` device, n < `TRNSOLVER_EIGH_NKI_MIN_N` (default 512) uses `torch.linalg.eigh`; otherwise the NKI path (Householder tridiagonalization, host QR iteration). The NKI path is single-tile (n ≤ 128) and falls back to `torch.linalg.eigh` above that (it raises under `TRNSOLVER_REQUIRE_NKI=1`), so at the default threshold every size runs aten. Host tensors on a TorchNeuron host take the same cutover, i.e. host LAPACK (v0.20.0). Off-device, `torch.linalg.eigh`.
- `jacobi` (#48): batched Jacobi for `(n, n)` or `(..., n, n)` input. On the native `neuron` device (FP32, n ≤ 128) it runs the SBUF-resident one-sided Jacobi kernel: one launch per sweep, each holding up to 128 tiles of 128 / n matrices (512 at n = 32) in SBUF. Elsewhere it runs a torch implementation (two-sided Jacobi as batched matmuls). Uses the lower triangle, like `torch.linalg.eigh`. For 33 ≤ n ≤ 128 the kernel is block Jacobi: per step the Tensor Engine forms each matrix's Gram matrix and applies one orthogonal matmul per block pair, and the Vector Engine only rotates the 16 × 16 pair Gram blocks.
- Multi-core (opt-in): `TRNSOLVER_EIGH_CORES=<k>|auto` splits a Jacobi batch over logical NeuronCores, one host thread per core (#48). With `TRNSOLVER_EIGH_POOL=proc` as well, a **host** batch goes to persistent worker processes instead, one per core (`TRNSOLVER_EIGH_POOL_CORES`, else `NEURON_RT_VISIBLE_CORES`), through shared memory (#29). The pool is the faster split (Trn2, n = 128, B = 4096, 8 host CPUs: 324 ms on 4 cores against 531 ms with threads and 655 ms for 8-thread batch-parallel LAPACK), but a NeuronCore belongs to one process: the calling process must not use those cores itself, so device-resident input keeps the thread split. Workers start on the first call (about 10 s, plus any kernel compile) and stay up; call `trnsolver.nki.eigh_pool.shutdown()` to free the cores. Scripts that use the pool need an `if __name__ == "__main__":` guard (the workers are spawned). `TRNSOLVER_JACOBI_SWEEPS_PER_LAUNCH=<k>` runs the scalar kernel's (n ≤ 32) first sweeps k per launch: 5–14% faster on one core (Trn2).
- `auto` also runs the Jacobi kernel for FP32 batches on the native `neuron` device inside a measured region (n ≤ 32 with B ≥ 512, 33 ≤ n ≤ 64 with B ≥ 256, 65 ≤ n ≤ 128 with B ≥ 1024, plus B ≥ 256 for n ≥ 96 and B ≥ 64 at n = 128), where it beats the aten cutover. `TRNSOLVER_EIGH_JACOBI_AUTO` overrides the region.

```python
eigenvalues, eigenvectors = trnsolver.eigh(A)
w, V = trnsolver.eigh(A_batch.to("neuron"), method="jacobi")  # (B, n), (B, n, n)
```

## `eigh_generalized(A, B)`

Generalized symmetric eigenproblem `A x = λ B x` with `B` SPD — the form that arises in the SCF iteration as `F C = S C ε`.

Reduces to standard form via Cholesky of `B`:

1. `B = L Lᵀ`
2. `A' = L⁻¹ A L⁻ᵀ`
3. `eigh(A') → (Λ, V')`
4. Back-transform `V = L⁻ᵀ V'`

```python
eigenvalues, eigenvectors = trnsolver.eigh_generalized(F, S)
```

The Cholesky fails (`LinAlgError`) when `B` is exactly singular and loses accuracy when it is nearly so, as the overlaps of large or diffuse basis sets are. For those, and to skip the per-call Cholesky in an SCF loop, pass an orthogonalizer:

### `eigh_generalized(A, B, tol=1e-10, *, X=None)`

With `X` (n × m) from [`orthogonalizer`](#orthogonalizers-a-tolerance-for-near-singular-s), it computes `A' = Xᴴ A X` (two GEMMs), `eigh(A')` (m × m) and `V = X V'`, and returns m eigenpairs; `B` is not used and may be `None`. `X` is cast to `A`'s dtype and device, so an FP32 `A` on the device keeps the GEMMs there (`trnblas.gemm` for real 2-D input) while `X` itself is built once, in float64 on the host.

```python
orth = trnsolver.orthogonalizer(S, "canonical", lindep=1e-7)  # once
w, C = trnsolver.eigh_generalized(F, S, X=orth.X)  # every iteration; orth.rank pairs
```

## Orthogonalizers: a tolerance for near-singular S

### `orthogonalizer(S, method="symmetric", lindep=1e-7, *, dtype=None, device=None)`

Returns `Orthogonalizer(X, rank, eigenvalues, pivots)`, with `Xᴴ S X = I_m` on the numerically independent subspace of `S`, where `m = rank ≤ n`. `S` is real symmetric or complex Hermitian, `(n, n)` or a batch `(..., n, n)`. The work is always float64 (complex128) on the host. `dtype` and `device` set only the returned `X`, which is float64 on the host by default.

| `method` | X | Kept when | Cost |
|---|---|---|---|
| `"symmetric"` (default) | Löwdin `S⁻¹ᐟ²` (n × n), when nothing is dropped; otherwise the canonical X | — | one eigh |
| `"canonical"` | `U_keep diag(s_keep⁻¹ᐟ²)` (n × m) | `s_i > lindep · max(s)` | one eigh |
| `"cholesky"` | `X[P, :] = L⁻ᴴ` with `S_PP = L Lᴴ`, zero on the other rows (n × m) | pivoted Cholesky continues while the largest remaining Schur-complement diagonal is `> lindep · max(diag S)` | `O(n m²)`, no eigensolve |

- **Threshold.** `lindep` is relative. A kept problem has condition number at most `1 / lindep` for the eigenvalue methods, so `X` amplifies rounding by at most `1/√lindep`. For a normalised AO basis `max(s) ≥ 1`, so the relative threshold is at least as strict as an absolute one of the same value (Psi4's default is 1e-7, PySCF's 1e-8, both absolute). `lindep=0` keeps every positive eigenvalue (or pivot).
- **Symmetric with drops.** When eigenvalues are dropped, no n × n `X` satisfies `Xᴴ S X = I`, so `"symmetric"` returns the canonical X. This is PySCF's convention. With nothing dropped it is `inv_sqrt_spd(S)`, so existing results do not change.
- **Cholesky threshold.** The Cholesky test is on Schur pivots, which are never smaller than `λ_min(S)`, so at the same `lindep` it keeps more functions than `"canonical"`, and the kept block is worse conditioned. For an FP32 SCF, use about `lindep=1e-5` with it (see below). `pivots` lists the kept basis functions in pivot order. The pivots come from LAPACK `?pstrf` when SciPy is installed, and from a torch loop otherwise.
- **Batches.** For a batch, `rank` is a LongTensor and `X` is `(..., n, max rank)`. For a matrix with a lower rank, the trailing columns are zero (and `pivots` is padded with −1).
- **Autograd.** It is differentiable through `S`. `"symmetric"` without drops, and `"cholesky"` for a fixed pivot set, give `X` itself. Canonical `X` is defined only up to the sign (phase) of each column, so only gauge-invariant functions of it, such as `X Xᴴ`, have a well-defined gradient.

**Measured (#72), DF-RHF, `examples/scf_df_rhf.py`, CPU.** benzene/aug-cc-pVTZ (n = 414, smallest eigenvalue of S 3.4e-7). `E − E_ref` is against PySCF; `E(C)` is the float64 energy at the converged orbitals.

| run | rank | FP64 E − E_ref | FP32 |
|---|---|---|---|
| `symmetric` / `canonical`, lindep 1e-7 | 411 | 1.4e-6 Eh (3 functions dropped) | converged, 23 iterations, E(C) − E_ref 4.7e-6 |
| `symmetric`, lindep 1e-9 (no drop, plain S⁻¹ᐟ²) | 414 | −5.7e-8 | not converged in 80 iterations |
| `generalized` (Cholesky of S) | 414 | −5.7e-8 | not converged in 80 iterations |
| `cholesky`, lindep 1e-7 | 414 | −5.7e-8 | not converged in 80 iterations |
| `cholesky`, lindep 1e-5 | 408 | — | converged, 14 iterations, E(C) − E_ref 8.7e-6 |

In float64 nothing has to be dropped at this size. In FP32 the dropped directions decide convergence.

C20H42/aug-cc-pVDZ (n = 838, smallest eigenvalue 4.1e-7) is milder. At lindep 1e-7 two functions are dropped, and every variant converges in FP32 (26–35 iterations). In float64 the two dropped functions raise the energy by 2.8e-5 Eh against the full basis (canonical −781.9162346 against −781.9162624 Eh for S⁻¹ᐟ², the Cholesky of S, and `cholesky`). The threshold trades that basis-set truncation against FP32 conditioning. Lower it, or use float64, when the truncation matters more.

## `density_purification(F, S=None, *, n_occ, X=None, method="canonical", iters=None, precision=None, bounds=None, ns_iters=None, ns_cond=1e6, ns_polynomial="minimax", transforms="auto")`

The SCF density matrix without eigenvectors (#149): matrix products only, a
fixed iteration count, fixed shapes, and no host synchronisation inside the
loop (each step's branch is a `torch.where` on a 0-d tensor). A fixed count
compiles into one static schedule; the on-device tridiagonalisation (#42) does
not fit that shape, so `eigh` falls back to the host.

- The orthonormal-basis Fock matrix is `F' = XᵀFX`. With `S` and no `X`,
  `X = S⁻¹ᐟ²` by `inv_sqrt_spd_ns` with a fixed minimax schedule
  (`ns_iteration_count(ns_cond, 50 eps)` iterations). Any `X` with
  `XᵀSX = I` works, including the rectangular `orthogonalizer(S).X`.
- `method="canonical"`: Palser–Manolopoulos canonical purification (Phys. Rev.
  B 58, 12704, 1998), two products per iteration, trace-conserving.
  `method="sp2"`: Niklasson's trace-correcting SP2 (Phys. Rev. B 66, 155115,
  2002), one product per iteration. The last two of the `iters` steps take a
  fixed branch, `2P − P²` and then `P²` (#164). After convergence, rounding
  decides SP2's trace test, and `‖P² − P‖` jumps above its floor at
  iterations that depend on the GEMM (CPU fp32, n = 1024: to 1.0e-3 against
  a floor of 1e-5). The fixed pair squares the error at both ends of the
  spectrum, so a converged loop ends at the floor at any iteration count.
- Spectral bounds of `F'` are Gershgorin discs unless `bounds=` is given.
- `transforms=` sets where `X`, `F' = XᵀFX` and `P = X P' Xᵀ` are computed.
  - `"device"`: the transforms in F's dtype on F's device, like `"native"`.
    Only the orthonormality of `X` goes to the host. When `X` is computed
    here, the fixed Newton–Schulz runs on F's device, and `XᵀSX − I` is then
    corrected in host float64 against S as given: `X ← X (I − R/2)` with
    `R = XᵀSX − I`, which leaves `−¾R² + ¼R³`. That is about five host n³
    products, once per geometry; pass S in float64 to keep its precision.
    `result.X` is that `X` in F's dtype on F's device, and with `X=result.X`
    nothing runs on the host. If the device iteration is too far off to
    correct (`‖XᵀSX − I‖_F/√n ≥ 0.1`), `X` comes from host float64
    Newton–Schulz, with a warning, and `result.x_refinements` is −1.
  - `"native"`: everything in F's dtype on F's device, including the
    Newton–Schulz `X`.
  - `"host64"` (opt-in): `X`, the transforms and the energy in float64 on the
    host, from S / X / F as given. Only the loop and its idempotency check
    run in F's dtype on F's device, and `result.X` is the float64 host `X`.
    It costs four host float64 n³ products per call.
  - `"auto"` (default): `"device"` for float32 F on a device with S or X
    given, else `"native"`, so CPU and float64 runs are unchanged.

  The energy `tr(P'F')` is accumulated in float64 in every mode (row sums in
  F's dtype, n values to the host), so it is not rounded to fp32's spacing at
  |E| (6e-5 at |E| = 600).

  Why `"device"` is the default. On Trn2 in window 9 (sp2, one logical core,
  host `eigh` on 2 vCPUs, synthetic spectra with κ(S) = 1e4), the fp32 loop
  alone was 29–54× faster than host fp64 `eigh` at n = 2048 / 3508. With
  `"host64"`, the previous default, it was only 2.8× end to end, because its
  host products took 3.9 of the 4.2 s per call at 3508. Its first call, which
  also runs host Newton–Schulz, took 7.3 / 34 s against `eigh`'s 2.6 / 12 s.

  | n | loop alone (s) | `"host64"` end to end (s) | `"host64"` first call (s) | host fp64 `eigh` (s) |
  |---|---|---|---|---|
  | 1024 | 0.061 | 0.165 | 0.96 | 0.355 |
  | 2048 | 0.090 | 0.942 | 7.30 | 2.634 |
  | 3508 | 0.221 | 4.226 | 34.45 | 12.006 |

  `"native"` lost about 3 digits of energy there (2.9e-3 to 3.2e-3 Ha). On
  the CPU nearly all of that comes from its fp32 Newton–Schulz `X`: the same
  `X` with float64 transforms is as far off. `"device"` corrects exactly that
  part. Per call it adds four fp32 products to the loop, so it should cost
  about the loop's time. CPU fp32 estimates, sp2, E err in Ha against host
  fp64 `eigh`, fp32 F and float64 S, `scripts/bench_purification.py --dtype float32`:

  | n | case | `"native"` | `"device"` | `"host64"` | `fp32orth` arm (fp64 F, loop only) |
  |---|---|---|---|---|---|
  | 1024 | gapped | 6.8e-3 | 5.9e-5 | 3.0e-5 | 1.2e-5 |
  | 1024 | small | 6.8e-3 | 9.4e-5 | 1.5e-5 | 1.0e-5 |
  | 2048 | gapped | 2.9e-2 | 3.2e-4 | 1.2e-4 | 3.2e-5 |
  | 2048 | small | 2.8e-2 | 5.5e-4 | 1.2e-5 | 3.9e-5 |
  | 3508 | gapped | 1.4e-1 | 2.8e-4 | 2.7e-4 | 1.8e-4 |
  | 3508 | small | 1.4e-1 | 1.6e-5 | 2.2e-4 | 1.9e-4 |

  The density error of `"device"` is within 1.2–4.2× of `"host64"`'s (P rel
  1.0e-4 to 8.2e-4 against 2.4e-5 to 6.7e-4). This Mac's fp32 GEMM is
  pessimistic. It is about 10× less accurate than exact products accumulated
  in fp32 per 128-row block, and `"native"` on Trn2 was 10–45× more accurate
  than on this CPU. With that blocked product as the GEMM, `"device"` and
  `"host64"` agree within 1–3× at n = 1024 / 2048 (2.6e-5 to 7.5e-5 against
  1.4e-5 to 8.1e-5 Ha). The window-10 bench measures the device itself.
- In an SCF, X depends only on the geometry. Pass S on the first iteration
  and `X=result.X` on every later one, or build X once with
  `trnsolver.orthogonalizer(S).X`:

  ```python
  r = trnsolver.density_purification(F, S64, n_occ=n_occ, method="sp2")
  X = r.X  # on F's device, in F's dtype ("device"); float64 on the host ("host64")
  while not converged:
      F = fock(r.P)
      r = trnsolver.density_purification(F, X=X, n_occ=n_occ, method="sp2")
  ```

  The transforms stay in the call, since F changes every iteration. A host
  float64 `X` passed to `"device"` is cast and copied to the device on every
  call; `result.X` from a `"device"` call is already there.
- Compiling: the loop (`matfun._purify_fixed`) traces to one graph under
  `torch.compile(fullgraph=True)`, but on Trn2 that pays only at n ≤ 1024
  (sp2, gapped: 0.0165 s compiled at 512; 0.041 s compiled against 0.062–0.068
  s eager at 1024). At 2048 the compiled loop was slower (0.121 against 0.091 s
  eager), at 3508 at parity, and the cold compile ran past 19 minutes at both.
  `density_purification` runs eagerly; compile the loop yourself only for
  n ≤ 1024.
- Returns a `PurificationResult`: `P` (the AO projector `X P' Xᵀ`, so
  `PSP = P`, `tr(PS) = n_occ`; the closed-shell density is `2P`), `P_orth`,
  `X`, `energy = tr(PF)`, `idempotency_error = ‖P'² − P'‖_F`,
  `trace_error = |tr P' − n_occ|`, `history` (`tr(P' − P'²)` at the start of
  each iteration, free of extra products), `iters`, `ns_iters`, `ns_residual`
  (with `"device"`: `‖XᵀSX − I‖_F/√m` of the corrected float64 `X`, before
  rounding to F's dtype), `x_refinements`.
- `iters` defaults to 80. Iterations to `tr(P' − P'²) < 1e-10` in fp64 on the
  synthetic spectra of `scripts/bench_purification.py` (core levels to −20,
  valence band, virtuals to +8; n = 64 / 512 / 1024 / 2048):

  | gap | canonical | SP2 |
  |---|---|---|
  | 0.5 | 27 / 30 / 32 / 33 | 35 / 39 / 40 / 42 |
  | 1e-2 | 42 / 57 / 63 / 69 | 55 / 58 / 60 / 62 |
  | 1e-6 | 66 / 99 / 123 / >150 | 97 / 105 / 108 / 113 |

  SP2 takes about one product per iteration where canonical takes two, and
  its count barely grows with n.

### `precision=`

Each product goes through a spec, per iteration:

| spec | product |
|---|---|
| `None`, `"native"` | `torch.matmul` in the iterate's dtype |
| `"fp32"` | operands cast to fp32, result cast back |
| `"fp64"`, `"ozaki1"`, `"ozaki2"` | `trnblas.gemm_fp64(scheme=...)`, result cast back |
| dict | `trnblas.gemm_fp64(**spec)`, e.g. `{"scheme": "ozaki2", "moduli": 14}` |
| callable | `(A, B) -> C` |
| list of the above | entry k for iteration k, the last entry after the end and for the transforms |

The iterate stays in the input dtype: low precision only enters as split
pieces inside `gemm_fp64`, never as the working precision (trnsci/trnsci#176).
A staged schedule such as `["fp32"] * 20 + ["ozaki1"]` (the TPU DFT precedent,
arXiv 2202.01255, ran fp32 iterations, then fp64-emulated ones) restores fp64
idempotency, but the occupied subspace keeps the O(fp32) rotation of the early
stage: at gap 0.5 the density error is 4e-6 / 2e-5 / 1e-4 at n = 256 / 1024 /
2048, while the energy error (second order in the rotation) is 1e-11 / 3e-10
/ 8e-9 relative. The SCF's own iterations
remove that rotation; a single purification does not.

## Backend notes

Householder tridiagonalization is n − 2 dependent BLAS-2 steps and leaves the Tensor Engine idle (#48). A parallel-ordered Jacobi step rotates n/2 disjoint pairs at once, so a batch of matrices advances in lockstep with no long dependency chain. In the kernel the Tensor Engine applies the step's partner permutation (an exact matmul shared by every tile) and the Vector Engine applies the rotations. For measurements see #48; the fair CPU baseline splits the batch across the same threads, which is 1.6–5.8× faster than one batched `torch.linalg.eigh` call (#54, v0.19.0).

## `occupied_subspace(F, k, *, guess=None, buffer=None, passes=4, tol="auto", rtol=0.1, degree=None, upper="gershgorin", refresh=None)`

Lowest `k` eigenpairs of a symmetric `F` for SCF, where `F` changes little between calls. Returns `(eigenvalues (k,), eigenvectors (n, k), state)`; pass `state` as `guess` on the next call.

- `guess=None` is a cold start: one full float64 host `eigh`, returned exactly.
- With a warm start, each pass runs a degree-8 scaled Chebyshev filter `Y = p(F) X` on a block of `kb = k + buffer` vectors (`buffer` defaults to about 15%, at least 8), splits off the correction `E = Y - X XᵀY`, and does a float64 Rayleigh-Ritz on `span[X, E]` on the host.
- The Rayleigh-Ritz keeps only the lowest `kb` of the `2 kb` Ritz pairs. When the unit-diagonal Gram of `[X, E]` is well conditioned (its smallest eigenvalue, bounded below by `1 / ‖L⁻¹‖²_F`, is above the drop threshold), one Cholesky reduces the pencil to a standard problem, which needs one `eigh` instead of two eigendecompositions. Otherwise it takes the rank-revealing path, which drops dependent correction columns.
- For FP32 `F` on the native `neuron` device, one pass is one NKI launch (`trnsolver/nki/subspace.py`, n·kb ≤ about 1024 × 512). `F` stays resident in SBUF, the filter is Tensor Engine GEMMs, and only the six kb × kb Gram blocks reach the host.
  - Each launch after a call's first one starts by applying the previous pass's block update, `X ← [X, E] Q`, on chip (`subspace_step_kernel`). `Q` arrives in the same host-to-device copy as the filter's scalars.
  - Only the last pass's update runs as device ops. `TRNSOLVER_SUBSPACE_FOLD=0` turns the folding off.
  - Elsewhere the same arithmetic runs as PyTorch (`subspace.filter_reference`, `subspace.step_reference`).
- The number of passes adapts to how far `F` moved:
  - `rtol`: stop once the wanted residuals of the block entering a pass have dropped to `rtol` times those the call started with. Early SCF iterations take up to `passes` passes, and late ones take one Rayleigh-Ritz.
  - `tol`: stop once they are below `tol` relative to the spectral scale. `"auto"` is 30 units of `F`'s rounding (3.6e-6 for FP32), the residual's noise floor. A converged SCF then gets the same orbitals back, so an FP32 energy test can see two identical energies in a row.
  - `refresh` (default off): return a full `eigh` when the first residual is above `refresh`.
- `upper`: the spectral upper bound for the filter: Gershgorin (default), `"cached"`, or a number.

The correction form matters in FP32. The filter grows core levels far below the HOMO much faster than the HOMO itself, and a Rayleigh-Ritz on `YᵀY` loses the HOMO. Degrees above about 12 lose accuracy even in the correction form, so the default is 8.

`examples/scf_df_rhf.py --solver subspace` uses it on `XᵀFX`.

Measured on Trn2 (one logical NeuronCore, host pinned to 2 CPUs, `GOMP_SPINCOUNT=10000`; #78, #85, #86):

- **Per call, fixed passes, n = 250 / 490 / 970** (`scripts/bench_occupied_subspace.py`, `tol=None, rtol=None`):
  - 2 passes: 5.6 / 9.3 / 34 ms, against 3.8 / 11.4 / 67 ms for aten `eigh` on the device tensor (7.8 / 12 / 40 ms before #86);
  - 1 pass: 3.6 / 5.4 / 18 ms.
- **Where the time goes:** the kernel takes 0.4–0.7 ms per pass. The host Rayleigh-Ritz takes 0.9 / 2.9 / 14 ms per pass, against 1.2 / 3.6 / 16 ms for the two-eigendecomposition path. At n = 970 it is one float64 `eigh` of the 372-wide reduced matrix. SciPy's subset driver (`syevr`) was 3.5× slower than the full MKL `eigh` on these threads, so it is not used.
- **Accuracy is unchanged:** after 2 passes the projector error is 1.4e-5 / 2.5e-5 / 6.0e-5, eigenvalues are within 1.2e-7 relative, and orthogonality is within 2.5e-7.
- **Host threads:** when the host threads share CPUs with the Neuron runtime, libgomp's default spin-wait after each host LAPACK call delays the next device operations by up to about 4 ms. `GOMP_SPINCOUNT=10000` removes that delay without slowing LAPACK. `OMP_WAIT_POLICY=PASSIVE` also removes it, but slows LAPACK.
- **DF-RHF time to convergence** (`bench_scf.py`, `neuron-nosync`, with the defaults above):

  | system | n_ao | full `eigh`: iterations, ms | `occupied_subspace`: iterations, ms |
  |---|---|---|---|
  | benzene | 114 | 11, 106 | 11, 128 |
  | C10H22 | 250 | 14, 191 | 14, 220 |
  | C20H42 | 490 | 16, 573 | 15, 520 |
  | C40H82 | 970 | 17, 3495 | 18, 3616 |

  - The eigh stage at n_ao = 490 / 970 drops from 12.1 / 62.5 to 8.8 / 42.2 ms.
  - No call after the cold start is a full `eigh`. The earlier `passes=2, refresh=3e-2` took 22 iterations and 5.6 s at n_ao = 970.
  - Below n_ao ≈ 300 the fixed per-call cost loses to aten `eigh`.
  - The FP32 energy test is at its noise floor at n_ao = 970: successive energies differ by 4 ulp (4.9e-4 Eh), against a threshold of 3.1e-4 Eh. Iteration counts there vary by ±3 between nearby settings.
