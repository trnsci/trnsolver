"""Complex self-adjoint problems: native complex against the real 2n x 2n embedding (#98).

For a self-adjoint H = A + iB the real embedding

    H~ = [[A, -B],
          [B,  A]]          (2n x 2n, real symmetric)

is an algebra homomorphism (embed(XY) = embed(X) embed(Y), embed(X^H) =
embed(X)^T), so a solve or a matrix function of H~ is the embedding of the
one of H, and the answer is its first block column: f(H) = f(H~)[:n, :n] +
i f(H~)[n:, :n]. Each eigenvalue of H appears twice in H~, and an
eigenvector [x; y] of H~ maps to an eigenvector x + iy of H
(`complex_eigh_from_embedding`). This script measures, before the embedding
is built into trnsolver, (1) native complex64 against the float32 embedding,
speed and accuracy, and (2) an fp64-class route for complex128 through the
float64 embedding with every O(n^3) product through ``trnblas.gemm_fp64``,
against native complex128 (whose device arithmetic is fp32).

Ops (``--ops``): ``eigh``; ``solve_spd`` (H X = B, ``--nrhs`` columns);
``inv_sqrt_spd`` (H^{-1/2}).

Routes (``--routes``), each from device-resident complex input to
device-resident complex output:

    native64    complex64 on --device
    native128   complex128 on --device
    embed32     float32 H~ on --device: the embedding, the op and the
                post-processing all run there (cluster bases of H, n x 2m
                each, are orthonormalised on the host)
    embed_fp64  H downloaded, float64 H~ on the host, every O(n^3) product
                through trnblas.gemm_fp64 on --device, result uploaded:
                  eigh          density_purification(H~, method="sp2",
                                precision="fp64"): the projector on the n/2
                                lowest eigenvectors, no eigenpairs
                  solve_spd     fp32 trnsolver.cholesky(H~) on --device, then
                                --ir-steps refinement steps with gemm_fp64
                                residuals (host float64 iterate)
                  inv_sqrt_spd  inv_sqrt_spd_ns(H~, k, polynomial="minimax",
                                precision="fp64")

Paths (``--paths``), timed and checked separately:

    api    trnsolver's public API under backend "auto", as a caller uses it
    torch  the raw torch ops trnsolver routes to (none for embed_fp64)

On ``--device neuron`` (TorchNeuron, trnsolver 0.27) these are:

    eigh native64      api: trnsolver.eigh -> torch.linalg.eigh on the device
                       (complex input never takes the NKI Householder path).
                       torch: torch.linalg.eigh.
    eigh native128     api: the float64 host guard: copy to the host, LAPACK
                       eigh in complex128, copy back (the host round trip).
                       torch: torch.linalg.eigh on the device (fp32
                       arithmetic).
    eigh embed32       api: trnsolver.eigh(H~); n' = 2n >= 512 tries the NKI
                       Householder path, which refuses n' > 128, then
                       torch.linalg.eigh on the device (n' < 512: the aten
                       cutover directly). torch: torch.linalg.eigh.
    solve_spd          api: trnsolver.solve_spd -> torch.linalg.cholesky and
                       two torch.linalg.solve_triangular on the device
                       (native128: the host round trip). torch: the same ops.
    inv_sqrt_spd       api: trnsolver.inv_sqrt_spd -> torch.linalg.eigh,
                       V diag(w^-1/2) V^H on the device (native128: the host
                       round trip). torch: the same ops.

``TRNSOLVER_FP64_ON_DEVICE=1`` would send native128 api to device aten too;
the meta line records the environment. On ``--device cpu`` every path is
host torch / LAPACK and gemm_fp64 is host fp64.

Matrices: H = U diag(lam) U^H, U Haar unitary (QR of a complex Gaussian), all
built on the host in complex128 from ``--seed`` and copied to the device
(on-device ``torch.randn`` is shape-sensitive, aws-neuron/aws-neuron-sdk#1439).

    eigh          lam = [-linspace(1, 1/cond, n/2), linspace(1/cond, 1, n - n/2)]:
                  condition number --cond, a gap of 2/cond at 0, and the n/2
                  negative eigenvalues as the occupied set of the projector
    solve_spd,    lam = linspace(1/cond, 1, n): SPD, condition number --cond
    inv_sqrt_spd
    case degen    (eigh only) the eigh spectrum with min(6, max(2, n // 8))
                  exactly two- and three-fold degenerate clusters (alternating),
                  none across the occupied boundary

Accuracy, on the host in complex128, against host torch.linalg.eigh /
torch.linalg.solve in complex128 (``accuracy``):

    eigh          eig_rel_err_max   max_i |lam_i - lam_i^ref| / |lam_i^ref|
                  eig_abs_err_max   max_i |lam_i - lam_i^ref| / ||H||_2
                  residual          ||H V - V diag(lam)||_F / ||H||_F
                  orth_err          ||V^H V - I||_F / sqrt(n)
                  vec_sin_max       largest sin(angle(v_i, v_i^ref)), simple
                                    eigenvalues
                  cluster_sin       per degenerate cluster [start, size, sin of
                                    the largest principal angle to the
                                    reference subspace]; cluster_sin_max
                  proj_err_2        ||P - P_ref||_2 for the occupied projector
                                    (sin of the largest principal angle between
                                    the occupied subspaces); also proj_rel_F,
                                    occ_sum_rel_err (tr(P H) against the sum of
                                    the occupied reference eigenvalues)
                  embed32 also: post_clusters (the clusters the post-processing
                  found, [position, size]) and pair_split_max
    solve_spd     rel_residual ||B - H X||_F / ||B||_F, rel_error ||X - X_ref||_F
                  / ||X_ref||_F (embed_fp64: ir_history, the relative residual
                  before each refinement step)
    inv_sqrt_spd  rel_error against X_ref = V_ref diag(lam_ref^-1/2) V_ref^H,
                  residual ||X H X - I||_F / sqrt(n), herm_err; embedded
                  routes also embed_struct_err (distance of the 2n result
                  from an embedding)

Timing: per path a first call (on the device it includes the compile; the
torch path runs after the api path and may reuse its compiled graphs) and
``--reps`` warm calls; each stage (embed / core / post) ends with a device
synchronize (``torch_neuronx.synchronize``). ``t_warm_median_s`` is the
median warm total. Device tensors are freed between cases
(aws-neuron/aws-neuron-sdk#1447). A path that raises is recorded as
``{"error": ...}`` and the run continues. ``--deadline`` stops starting new
rows after that many seconds; ``--json`` is rewritten after every row, so a
cut-off run keeps its data. One ``RESULT {json}`` line per (op, route, n,
case); ``row_wall_s`` is the row's wall time (paths, checks, frees) and
``setup_s`` the case's host setup (matrices and references).

``python -P`` (Python 3.11+) keeps the script's directory off sys.path.

    python -P scripts/bench_complex_embedding.py --device cpu --n 64 128 --reps 1
    python -P scripts/bench_complex_embedding.py --device neuron --n 500 \\
        --routes native64 native128 embed32 --json cx_500.json
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import importlib.metadata
import json
import math
import os
import statistics
import sys
import time
import traceback
import warnings

import torch

F32, F64, C64, C128 = torch.float32, torch.float64, torch.complex64, torch.complex128
OPS = ("eigh", "solve_spd", "inv_sqrt_spd")
ROUTES = ("native64", "native128", "embed32", "embed_fp64")
CASES = ("rand", "degen")
PATHS = ("api", "torch")
HOST = torch.device("cpu")

PATH_NOTES = {
    ("eigh", "native64", "api"): "trnsolver.eigh -> torch.linalg.eigh (complex64)",
    ("eigh", "native128", "api"): "trnsolver.eigh; on neuron the float64 host guard: "
    "host LAPACK eigh in complex128, result copied back",
    ("eigh", "embed32", "api"): "embed; trnsolver.eigh(float32 2n) -> torch.linalg.eigh "
    "(after the NKI Householder refusal at n' > 128); post-process",
    ("eigh", "embed_fp64", "api"): "download; float64 embed on the host; "
    "density_purification(sp2, precision='fp64'): products through trnblas.gemm_fp64; "
    "occupied projector only; upload",
    ("solve_spd", "native64", "api"): "trnsolver.solve_spd -> cholesky + 2 solve_triangular "
    "(complex64)",
    ("solve_spd", "native128", "api"): "trnsolver.solve_spd; on neuron the host guard "
    "(host LAPACK in complex128)",
    ("solve_spd", "embed32", "api"): "embed; trnsolver.solve_spd(float32 2n); unembed",
    ("solve_spd", "embed_fp64", "api"): "download; fp32 trnsolver.cholesky(H~) on the device; "
    "iterative refinement, residuals through trnblas.gemm_fp64; upload",
    ("inv_sqrt_spd", "native64", "api"): "trnsolver.inv_sqrt_spd -> torch.linalg.eigh + "
    "V diag V^H (complex64)",
    ("inv_sqrt_spd", "native128", "api"): "trnsolver.inv_sqrt_spd; on neuron the host guard "
    "(host LAPACK in complex128)",
    ("inv_sqrt_spd", "embed32", "api"): "embed; trnsolver.inv_sqrt_spd(float32 2n); unembed",
    ("inv_sqrt_spd", "embed_fp64", "api"): "download; float64 embed; "
    "inv_sqrt_spd_ns(minimax, precision='fp64'): products through trnblas.gemm_fp64; upload",
    ("eigh", "native64", "torch"): "torch.linalg.eigh (complex64)",
    ("eigh", "native128", "torch"): "torch.linalg.eigh (complex128; fp32 arithmetic on neuron)",
    ("eigh", "embed32", "torch"): "embed; torch.linalg.eigh(float32 2n); post-process",
    ("solve_spd", "native64", "torch"): "torch.linalg.cholesky + 2 solve_triangular (complex64)",
    ("solve_spd", "native128", "torch"): "torch.linalg.cholesky + 2 solve_triangular "
    "(complex128; fp32 arithmetic on neuron)",
    ("solve_spd", "embed32", "torch"): "embed; cholesky + 2 solve_triangular (float32 2n); unembed",
    ("inv_sqrt_spd", "native64", "torch"): "torch.linalg.eigh + V diag V^H (complex64)",
    ("inv_sqrt_spd", "native128", "torch"): "torch.linalg.eigh + V diag V^H "
    "(complex128; fp32 arithmetic on neuron)",
    ("inv_sqrt_spd", "embed32", "torch"): "embed; torch.linalg.eigh + V diag V^H "
    "(float32 2n); unembed",
}


# ----------------------------------------------------------------------
# The embedding (any device; no conjugate views, aws-neuron-sdk#1455)
# ----------------------------------------------------------------------


def embed(H: torch.Tensor) -> torch.Tensor:
    """[[Re H, -Im H], [Im H, Re H]] for complex H (n, n)."""
    A, B = H.real, H.imag
    return torch.cat([torch.cat([A, -B], 1), torch.cat([B, A], 1)], 0)


def embed_cols(X: torch.Tensor) -> torch.Tensor:
    """[Re X; Im X] for complex X (n, k): the first block column of embed(X)."""
    return torch.cat([X.real, X.imag], 0)


def unembed(Mt: torch.Tensor) -> torch.Tensor:
    """M from embed(M) (2n, 2n), read off the first block column."""
    n = Mt.shape[0] // 2
    return torch.complex(Mt[:n, :n], Mt[n:, :n])


def unembed_cols(Xt: torch.Tensor) -> torch.Tensor:
    """X (n, k) from [Re X; Im X] (2n, k)."""
    n = Xt.shape[0] // 2
    return torch.complex(Xt[:n], Xt[n:])


def embed_struct_err(Mt: torch.Tensor) -> float:
    """(||M11 - M22||_F + ||M12 + M21||_F) / ||Mt||_F: 0 for an exact embedding."""
    Mt = Mt.detach().to(HOST, F64)
    n = Mt.shape[0] // 2
    d = (Mt[:n, :n] - Mt[n:, n:]).norm() + (Mt[:n, n:] + Mt[n:, :n]).norm()
    return float(d / Mt.norm())


def default_rtol(dtype: torch.dtype) -> float:
    """Relative gap (to max |w|) below which eigenvalues of H~ share a cluster."""
    return 1e-9 if dtype in (F64, C128) else 1e-4


def pair_groups(w: torch.Tensor, rtol: float) -> list[tuple[int, int]]:
    """Ranges [s, e) of the ascending eigenvalues w (2n,) of H~, each holding
    the 2m copies of m eigenvalues of H (m = 1 for a simple eigenvalue).

    Neighbours closer than ``rtol * max|w|`` share a run; a run of odd length
    (a pair split by more than the tolerance) is merged with the next.
    """
    w = w.detach().to(HOST, F64)
    if w.numel() % 2:
        raise ValueError(f"an embedding has an even number of eigenvalues; got {w.numel()}")
    scale = float(w.abs().max()) if w.numel() else 0.0
    cuts = ((w[1:] - w[:-1]) > rtol * scale).nonzero().flatten().add(1).tolist()
    groups, start = [], 0
    for e in cuts + [w.numel()]:
        if (e - start) % 2 == 0:
            groups.append((start, e))
            start = e
    return groups


def complex_eigh_from_embedding(
    w2: torch.Tensor, V2: torch.Tensor, rtol: float | None = None
) -> tuple[torch.Tensor, torch.Tensor, list[tuple[int, int]]]:
    """Eigenpairs of H from ``(w2, V2) = eigh(embed(H))``.

    ``w2`` (2n,) ascending and ``V2`` (2n, 2n) real. Returns ``(w, V, multi)``:
    w (n,) ascending in w2's dtype, V (n, n) complex with unit columns, both
    on V2's device, and ``multi``, the clusters of H found, as (first index in
    w, size) for size > 1. Columns are orthonormal within a cluster; across
    clusters only to the accuracy of the eigenvectors, since real orthogonality
    of [x_i; y_i] and [x_j; y_j] gives Re(v_i^H v_j) = 0, and Im(v_i^H v_j) is
    0 only for exact eigenvectors.

    Each eigenvalue of H appears twice in H~: its eigenvector v = x + iy gives
    [x; y] and [-y; x] (the image of iv), so a pair of columns of V2 spans
    {[Re cv; Im cv] : c complex} and either column maps to v up to a phase.
    For a simple eigenvalue one column per pair is taken, [x; y] -> x + iy,
    normalised. An m-fold cluster of H is a 2m-dimensional eigenspace of H~,
    and eigh's basis of it is not aligned with the pairs: one column per pair
    can map to complex-dependent vectors (v and iv). So all 2m columns are
    mapped, and the m leading left singular vectors of the n x 2m image (its
    singular values are sqrt(2), m times, and 0) are an orthonormal basis in
    the complex inner product. That runs on the host in float64 (the
    clusters are small) and is cast back. Eigenvalues are the means of the
    pairs. Within a cluster any orthonormal basis is an eigenbasis only if
    the cluster is exactly degenerate; a tolerance that merges distinct
    eigenvalues gives their invariant subspace, not their eigenvectors.
    """
    n2 = w2.shape[-1]
    n = n2 // 2
    if rtol is None:
        rtol = default_rtol(V2.dtype)
    groups = pair_groups(w2, rtol)
    wh = w2.detach().to(HOST, F64)
    lam = torch.empty(n, dtype=F64)
    single, single_pos, multi = [], [], []
    pos = 0
    for s, e in groups:
        m = (e - s) // 2
        lam[pos : pos + m] = wh[s:e].view(m, 2).mean(1)
        if m == 1:
            single.append(s)
            single_pos.append(pos)
        else:
            multi.append((s, e, pos, m))
        pos += m
    cdt = C128 if V2.dtype == F64 else C64
    pieces, order = [], []
    if single:
        idx = torch.tensor(single).to(V2.device)
        W = V2.index_select(1, idx)
        W = W / torch.linalg.vector_norm(W, dim=0, keepdim=True)
        pieces.append(torch.complex(W[:n], W[n:]))
        order += single_pos
    for s, e, p, m in multi:
        W = V2[:, s:e].detach().to(HOST, F64)
        Uc = torch.linalg.svd(torch.complex(W[:n], W[n:]), full_matrices=False)[0]
        pieces.append(Uc[:, :m].to(V2.device, cdt))
        order += range(p, p + m)
    V = torch.cat(pieces, 1) if len(pieces) > 1 else pieces[0]
    perm = torch.argsort(torch.tensor(order))
    if not torch.equal(perm, torch.arange(n)):
        V = V.index_select(1, perm.to(V2.device))
    return lam.to(V2.device, w2.dtype), V, [(p, m) for _, _, p, m in multi]


# ----------------------------------------------------------------------
# Test matrices and host references (complex128)
# ----------------------------------------------------------------------


def haar_unitary(n: int, g: torch.Generator) -> torch.Tensor:
    Z = torch.complex(
        torch.randn(n, n, generator=g, dtype=F64), torch.randn(n, n, generator=g, dtype=F64)
    )
    Q, R = torch.linalg.qr(Z)
    d = torch.diagonal(R)
    return Q * (d / d.abs()).unsqueeze(0)


def degenerate_clusters(n: int, n_occ: int) -> list[tuple[int, int]]:
    """(start, size) of exactly degenerate clusters, alternately 2 and 3, spread
    over the spectrum and none across the occupied boundary n_occ."""
    k = min(6, max(2, n // 8))
    out = []
    for j in range(k):
        m = 2 if j % 2 == 0 else 3
        p = int((j + 0.5) * n / k) - m // 2
        if p < n_occ < p + m:
            p = n_occ
        out.append((max(0, min(p, n - m)), m))
    return out


def eigh_spectrum(n: int, cond: float, case: str):
    """(lam ascending, clusters, n_occ) for the eigh matrix."""
    n_occ = n // 2
    lam = torch.cat(
        [
            -torch.linspace(1.0, 1.0 / cond, n_occ, dtype=F64),
            torch.linspace(1.0 / cond, 1.0, n - n_occ, dtype=F64),
        ]
    )
    clusters = []
    if case == "degen":
        clusters = degenerate_clusters(n, n_occ)
        for p, m in clusters:
            lam[p : p + m] = lam[p]
    return lam, clusters, n_occ


def hermitian(U: torch.Tensor, lam: torch.Tensor) -> torch.Tensor:
    H = (U * lam.to(C128)) @ U.mH
    return 0.5 * (H + H.mH)


class Problem:
    """Host complex128 matrices and references for one (n, case)."""

    def __init__(self, n: int, case: str, args, ops):
        t_setup = time.perf_counter()
        self.n, self.case = n, case
        g = torch.Generator().manual_seed(args.seed * 1000003 + n * 7 + CASES.index(case))
        U = haar_unitary(n, g)
        self.H = self.S = self.B = None
        self.t_ref = {}
        if "eigh" in ops:
            lam, self.clusters, self.n_occ = eigh_spectrum(n, args.cond, case)
            self.H = hermitian(U, lam)
            t0 = time.perf_counter()
            self.lam_ref, self.V_ref = torch.linalg.eigh(self.H)
            self.t_ref["eigh"] = time.perf_counter() - t0
            Vo = self.V_ref[:, : self.n_occ]
            self.P_ref = Vo @ Vo.mH
        if case == "rand" and ("solve_spd" in ops or "inv_sqrt_spd" in ops):
            self.lam_min = 1.0 / args.cond
            self.S = hermitian(U, torch.linspace(1.0 / args.cond, 1.0, n, dtype=F64))
            X_true = torch.complex(
                torch.randn(n, args.nrhs, generator=g, dtype=F64),
                torch.randn(n, args.nrhs, generator=g, dtype=F64),
            )
            self.B = self.S @ X_true
            t0 = time.perf_counter()
            self.X_solve_ref = torch.linalg.solve(self.S, self.B)
            self.t_ref["solve_spd"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            w, V = torch.linalg.eigh(self.S)
            self.X_isqrt_ref = (V * w.rsqrt().to(C128)) @ V.mH
            self.t_ref["inv_sqrt_spd"] = time.perf_counter() - t0
        self.t_setup = time.perf_counter() - t_setup


# ----------------------------------------------------------------------
# Accuracy (host complex128)
# ----------------------------------------------------------------------


def _h(t: torch.Tensor, dtype=C128) -> torch.Tensor:
    return t.detach().to(HOST, dtype)


def _sin_max(Q_ref: torch.Tensor, V: torch.Tensor) -> float:
    """sin of the largest principal angle between span(Q_ref) (orthonormal) and span(V)."""
    Q, _ = torch.linalg.qr(V)
    return float(torch.linalg.matrix_norm(Q - Q_ref @ (Q_ref.mH @ Q), ord=2))


def projector_metrics(prob: Problem, P: torch.Tensor) -> dict:
    D = P - prob.P_ref
    D = 0.5 * (D + D.mH)
    occ = float(prob.lam_ref[: prob.n_occ].sum())
    return {
        "proj_err_2": float(torch.linalg.eigvalsh(D).abs().max()),
        "proj_rel_F": float(D.norm() / prob.P_ref.norm()),
        "occ_sum_rel_err": abs(float((P * prob.H.mT).sum().real) - occ) / abs(occ),
    }


def eigh_metrics(prob: Problem, lam: torch.Tensor, V: torch.Tensor) -> dict:
    lam, V = _h(lam, F64), _h(V)
    H, lr, Vr = prob.H, prob.lam_ref, prob.V_ref
    n = H.shape[0]
    d = (lam - lr).abs()
    m = {
        "eig_rel_err_max": float((d / lr.abs()).max()),
        "eig_abs_err_max": float(d.max() / lr.abs().max()),
        "residual": float((H @ V - V * lam.to(C128)).norm() / H.norm()),
        "orth_err": float((V.mH @ V - torch.eye(n, dtype=C128)).norm() / math.sqrt(n)),
    }
    in_cluster = torch.zeros(n, dtype=torch.bool)
    cl = []
    for p, k in prob.clusters:
        in_cluster[p : p + k] = True
        cl.append([p, k, _sin_max(Vr[:, p : p + k], V[:, p : p + k])])
    simple = (~in_cluster).nonzero().flatten()
    if simple.numel():
        Vs, Us = V[:, simple], Vr[:, simple]
        c = (Us.conj() * Vs).sum(0)
        m["vec_sin_max"] = float(((Vs - Us * c).norm(dim=0) / Vs.norm(dim=0)).clamp(max=1.0).max())
    m["cluster_sin"] = cl
    m["cluster_sin_max"] = max((c[2] for c in cl), default=None)
    Vo = V[:, : prob.n_occ]
    m.update(projector_metrics(prob, Vo @ Vo.mH))
    return m


def solve_metrics(prob: Problem, X: torch.Tensor) -> dict:
    X = _h(X)
    return {
        "rel_residual": float((prob.B - prob.S @ X).norm() / prob.B.norm()),
        "rel_error": float((X - prob.X_solve_ref).norm() / prob.X_solve_ref.norm()),
    }


def inv_sqrt_metrics(prob: Problem, X: torch.Tensor) -> dict:
    X = _h(X)
    n = X.shape[0]
    R = X @ prob.S @ X - torch.eye(n, dtype=C128)
    return {
        "rel_error": float((X - prob.X_isqrt_ref).norm() / prob.X_isqrt_ref.norm()),
        "residual": float(R.norm() / math.sqrt(n)),
        "herm_err": float((X - X.mH).norm() / X.norm()),
    }


# ----------------------------------------------------------------------
# Routes
# ----------------------------------------------------------------------


def torch_solve_spd(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """What trnsolver.solve_spd runs: Cholesky, then two triangular solves."""
    L = torch.linalg.cholesky(A)
    Y = torch.linalg.solve_triangular(L, B, upper=False)
    return torch.linalg.solve_triangular(L.mH.resolve_conj(), Y, upper=True)


def torch_inv_sqrt_spd(A: torch.Tensor) -> torch.Tensor:
    """What trnsolver.inv_sqrt_spd runs: V diag(w^-1/2) V^H from torch.linalg.eigh."""
    w, V = torch.linalg.eigh(A)
    d = 1.0 / torch.sqrt(torch.clamp(w, min=1e-12))
    return V @ torch.diag_embed(d.to(V.dtype)) @ V.mH.resolve_conj()


def ir_solve(Ht64, Ht32, Bt64, steps: int, dev: torch.device):
    """X (host float64) with H~ X = B~: fp32 Cholesky of H~ on ``dev``, then
    ``steps`` refinement steps whose residual B~ - H~ X is fp64-class
    (trnblas.gemm_fp64). Returns (X, relative residual before each step)."""
    import trnsolver
    from trnsolver import _precision

    gemm = _precision.resolve("fp64")
    L = trnsolver.cholesky(Ht32)
    Lt = L.mT

    def corr(R):
        Y = torch.linalg.solve_triangular(L, R.to(dev, F32), upper=False)
        return torch.linalg.solve_triangular(Lt, Y, upper=True).to(HOST, F64)

    X = corr(Bt64)
    bn = float(Bt64.norm())
    hist = []
    for _ in range(steps):
        R = Bt64 - gemm(Ht64, X)
        hist.append(float(R.norm()) / bn)
        X = X + corr(R)
    return X, hist


def ns_schedule(prob: Problem, args) -> tuple[int, float]:
    """(iterations, cond) for inv_sqrt_spd_ns on H~: cond bounds s / lambda_min,
    s the norm-bound scaling inv_sqrt_spd_ns uses, lambda_min from the construction."""
    from trnsolver.matfun import _ns_scale, ns_iteration_count

    s = float(_ns_scale(embed(prob.S), "bound"))
    cond = 1.1 * s / prob.lam_min
    return ns_iteration_count(cond, 50 * torch.finfo(F64).eps, "minimax"), cond


def build(op: str, route: str, path: str, prob: Problem, dev: torch.device, args):
    """(stages, finish, info): ``stages`` is [(name, fn)], each fn taking the
    previous stage's output; ``finish(out)`` gives the outputs for the metrics
    (untimed). Inputs are put on ``dev`` here, outside the timing."""
    import trnsolver as ts

    info: dict = {}
    if route in ("native64", "native128"):
        dt = C64 if route == "native64" else C128
        if op == "eigh":
            H = prob.H.to(dt).to(dev)
            f = ts.eigh if path == "api" else torch.linalg.eigh
            return [("core", lambda _: f(H))], lambda o: {"lam": o[0], "V": o[1]}, info
        if op == "solve_spd":
            H, B = prob.S.to(dt).to(dev), prob.B.to(dt).to(dev)
            f = ts.solve_spd if path == "api" else torch_solve_spd
            return [("core", lambda _: f(H, B))], lambda o: {"X": o}, info
        H = prob.S.to(dt).to(dev)
        f = ts.inv_sqrt_spd if path == "api" else torch_inv_sqrt_spd
        return [("core", lambda _: f(H))], lambda o: {"X": o}, info

    if route == "embed32":
        rtol = args.cluster_rtol
        if op == "eigh":
            H = prob.H.to(C64).to(dev)
            f = ts.eigh if path == "api" else torch.linalg.eigh

            def post(wV):
                return (*complex_eigh_from_embedding(wV[0], wV[1], rtol), wV[0])

            def finish(o):
                w2 = _h(o[3], F64)
                split = float((w2[1::2] - w2[0::2]).abs().max() / w2.abs().max())
                return {"lam": o[0], "V": o[1], "post_clusters": o[2], "pair_split": split}

            return [("embed", lambda _: embed(H)), ("core", f), ("post", post)], finish, info
        if op == "solve_spd":
            H, B = prob.S.to(C64).to(dev), prob.B.to(C64).to(dev)
            f = ts.solve_spd if path == "api" else torch_solve_spd
            stages = [
                ("embed", lambda _: (embed(H), embed_cols(B))),
                ("core", lambda HB: f(*HB)),
                ("post", unembed_cols),
            ]
            return stages, lambda o: {"X": o}, info
        H = prob.S.to(C64).to(dev)
        f = ts.inv_sqrt_spd if path == "api" else torch_inv_sqrt_spd
        stages = [
            ("embed", lambda _: embed(H)),
            ("core", f),
            ("post", lambda Xt: (unembed(Xt), Xt)),
        ]
        return stages, lambda o: {"X": o[0], "Xt": o[1]}, info

    # embed_fp64: host float64 iterate, gemm_fp64 products on dev.
    if op == "eigh":
        H = prob.H.to(dev)
        info.update(method="density_purification sp2, precision='fp64'", iters=args.purify_iters)

        def core(Ht):
            return ts.density_purification(
                Ht, n_occ=2 * prob.n_occ, method="sp2", iters=args.purify_iters, precision="fp64"
            )

        stages = [
            ("embed", lambda _: embed(H.to(HOST))),
            ("core", core),
            ("post", lambda r: (unembed(r.P).to(dev), r)),
        ]
        return stages, lambda o: {"P": o[0], "res": o[1]}, info
    if op == "solve_spd":
        H, B = prob.S.to(dev), prob.B.to(dev)
        info.update(method="fp32 Cholesky + gemm_fp64 iterative refinement", ir_steps=args.ir_steps)

        def emb(_):
            Ht = embed(H.to(HOST))
            return Ht, Ht.to(F32).to(dev), embed_cols(B.to(HOST))

        stages = [
            ("embed", emb),
            ("core", lambda t: ir_solve(*t, args.ir_steps, dev)),
            ("post", lambda o: (unembed_cols(o[0]).to(dev), o[1])),
        ]
        return stages, lambda o: {"X": o[0], "ir_history": o[1]}, info
    H = prob.S.to(dev)
    k, cond = ns_schedule(prob, args)
    info.update(method="inv_sqrt_spd_ns minimax, precision='fp64'", ns_iters=k, ns_cond=cond)

    def core(Ht):
        return ts.inv_sqrt_spd_ns(Ht, k, polynomial="minimax", cond=cond, precision="fp64")

    stages = [
        ("embed", lambda _: embed(H.to(HOST))),
        ("core", core),
        ("post", lambda o: (unembed(o[0]).to(dev), o[0], o[2])),
    ]
    return stages, lambda o: {"X": o[0], "Xt": o[1], "ns_residual": o[2]}, info


def metrics(op: str, route: str, prob: Problem, out: dict) -> dict:
    if op == "eigh":
        if "P" in out:
            r = out["res"]
            m = projector_metrics(prob, _h(out["P"]))
            hist = r.history.double()
            below = (hist < 1e-10).nonzero().flatten()
            m.update(
                idempotency_error=r.idempotency_error,
                trace_error=r.trace_error,
                iters_to_conv=int(below[0]) if below.numel() else None,
            )
            return m
        m = eigh_metrics(prob, out["lam"], out["V"])
        if "post_clusters" in out:
            m["post_clusters"] = [list(c) for c in out["post_clusters"]]
            m["pair_split_max"] = out["pair_split"]
        return m
    if op == "solve_spd":
        m = solve_metrics(prob, out["X"])
        if "ir_history" in out:
            m["ir_history"] = out["ir_history"]
        return m
    m = inv_sqrt_metrics(prob, out["X"])
    if "Xt" in out:
        m["embed_struct_err"] = embed_struct_err(out["Xt"])
    if "ns_residual" in out:
        m["ns_residual"] = out["ns_residual"]
    return m


# ----------------------------------------------------------------------
# Timing
# ----------------------------------------------------------------------


def make_sync(dev: torch.device):
    if dev.type == "cpu":
        return lambda: None
    import torch_neuronx

    sync = getattr(torch_neuronx, "synchronize", None)
    return sync if sync is not None else torch_neuronx.neuron.synchronize


def free_device(dev: torch.device) -> None:
    """Drop unreferenced tensors, and the device's cached blocks if it has a cache
    (aws-neuron-sdk#1447)."""
    gc.collect()
    if dev.type == "cpu":
        return
    empty = getattr(getattr(torch, "neuron", None), "empty_cache", None)
    if empty is not None:
        with contextlib.suppress(Exception):  # best effort
            empty()


def _err(e: BaseException) -> str:
    return f"{type(e).__name__}: {str(e)[:600]}"


def _out_device(out: dict) -> str | None:
    for v in out.values():
        if isinstance(v, torch.Tensor):
            return str(v.device)
    return None


def run_path(op, route, path, prob, dev, sync, args) -> dict:
    res: dict = {"path": PATH_NOTES[(op, route, path)]}
    state = {"stage": "setup", "call": "first"}
    try:
        stages, finish, info = build(op, route, path, prob, dev, args)
    except Exception as e:
        res.update(error=_err(e), stage="setup")
        return res
    res.update(info)

    def call(times):
        x = None
        for name, fn in stages:
            state["stage"] = name
            t0 = time.perf_counter()
            x = fn(x)
            sync()
            times[name] = time.perf_counter() - t0
        return x

    try:
        first: dict = {}
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter("always")
            out = call(first)
        msgs = sorted({str(w.message)[:300] for w in wl})
        if msgs:
            res["warnings"] = msgs
        res["t_first_s"] = sum(first.values())
        res["first_stages_s"] = first
        warm = []
        state["call"] = "warm"
        for _ in range(args.reps):
            out = None
            t: dict = {}
            out = call(t)
            warm.append(t)
    except Exception as e:
        res.update(error=_err(e), stage=state["stage"], call=state["call"])
        traceback.print_exc(limit=4)
        return res
    finally:
        stages = None
    if warm:
        tot = [sum(t.values()) for t in warm]
        res["t_warm_median_s"] = statistics.median(tot)
        res["t_warm_min_s"] = min(tot)
        res["t_warm_s"] = tot
        res["warm_stages_median_s"] = {k: statistics.median([t[k] for t in warm]) for k in warm[0]}
    try:
        o = finish(out)
        out = None
        res["out_device"] = _out_device(o)
        res["accuracy"] = metrics(op, route, prob, o)
    except Exception as e:
        res["accuracy_error"] = _err(e)
        traceback.print_exc(limit=4)
    return res


# ----------------------------------------------------------------------
# Reporting
# ----------------------------------------------------------------------


def meta(args, dev) -> dict:
    v = {"python": sys.version.split()[0]}
    for dist in ("torch", "trnsolver", "trnblas", "torch-neuronx", "nki", "neuronx-cc"):
        try:
            v[dist] = importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            v[dist] = None
    env = {
        k: os.environ[k]
        for k in sorted(os.environ)
        if k.startswith(("TRNSOLVER_", "TRNBLAS_", "TRNSCI_", "NEURON_", "NKI_"))
        or k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
    }
    import trnsolver

    m = {
        "args": vars(args),
        "device": str(dev),
        "versions": v,
        "env": env,
        "torch_threads": torch.get_num_threads(),
        "trnsolver_backend": trnsolver.get_backend(),
    }
    try:
        from trnsolver.nki.dispatch import _get_dispatch_path

        m["trnsolver_dispatch_path"] = _get_dispatch_path()
        from trnblas.nki.dispatch import _ozaki_route

        m["gemm_fp64_route"] = _ozaki_route()
    except Exception as e:  # informational only
        m["dispatch_error"] = _err(e)
    return m


def _key_err(row: dict, path: str):
    a = row.get(path, {}).get("accuracy") or {}
    if row["op"] == "eigh":
        return a.get("eig_rel_err_max", a.get("proj_err_2"))
    return a.get("rel_error")


def _fmt(v, spec):
    return "-" if v is None else format(v, spec)


def table(rows) -> str:
    out = [
        "| op | route | n | case | path | first (s) | warm median (s) | key error |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        for p in PATHS:
            d = r.get(p)
            if d is None:
                continue
            if "error" in d or "skipped" in d:
                note = d.get("error", d.get("skipped", ""))[:60]
                out.append(
                    f"| {r['op']} | {r['route']} | {r['n']} | {r['case']} | {p} | {note} | | |"
                )
                continue
            out.append(
                f"| {r['op']} | {r['route']} | {r['n']} | {r['case']} | {p} | "
                f"{_fmt(d.get('t_first_s'), '.3f')} | {_fmt(d.get('t_warm_median_s'), '.4f')} | "
                f"{_fmt(_key_err(r, p), '.2e')} |"
            )
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--device", default="cpu", choices=["cpu", "neuron"])
    ap.add_argument("--n", type=int, nargs="+", default=[500, 1000, 2000])
    ap.add_argument("--ops", nargs="+", default=list(OPS), choices=OPS)
    ap.add_argument("--routes", nargs="+", default=list(ROUTES), choices=ROUTES)
    ap.add_argument("--paths", nargs="+", default=list(PATHS), choices=PATHS)
    ap.add_argument("--cases", nargs="+", default=list(CASES), choices=CASES)
    ap.add_argument("--reps", type=int, default=3, help="warm calls per path (median)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cond", type=float, default=1e3, help="condition number of H")
    ap.add_argument("--nrhs", type=int, default=8, help="solve_spd right-hand sides")
    ap.add_argument("--ir-steps", type=int, default=4, help="embed_fp64 solve_spd refinement")
    ap.add_argument("--purify-iters", type=int, default=70, help="embed_fp64 eigh SP2 iterations")
    ap.add_argument("--cluster-rtol", type=float, default=None, help="post-processing tolerance")
    ap.add_argument("--deadline", type=float, default=1080.0, help="seconds; stop starting rows")
    ap.add_argument("--json", default=None, help="write meta and rows here (after every row)")
    args = ap.parse_args(argv)
    t_start = time.perf_counter()
    if args.device == "neuron":
        import torch_neuronx  # noqa: F401
    dev = torch.device(args.device)
    sync = make_sync(dev)
    info = meta(args, dev)
    print("META " + json.dumps(info), flush=True)
    doc = {"meta": info, "rows": [], "skipped": []}

    def dump():
        if args.json:
            with open(args.json, "w") as f:
                json.dump(doc, f, indent=1)

    for n in args.n:
        for case in args.cases:
            ops = [op for op in args.ops if op == "eigh" or case == "rand"]
            if not ops:
                continue
            if time.perf_counter() - t_start > args.deadline:
                doc["skipped"] += [f"{op}/{r}/{n}/{case}" for op in ops for r in args.routes]
                continue
            prob = Problem(n, case, args, ops)
            for op in ops:
                for route in args.routes:
                    if time.perf_counter() - t_start > args.deadline:
                        doc["skipped"].append(f"{op}/{route}/{n}/{case}")
                        continue
                    t_row = time.perf_counter()
                    row = {
                        "op": op,
                        "route": route,
                        "n": n,
                        "case": case,
                        "n_embedded": 2 * n if route.startswith("embed") else None,
                        "cond": args.cond,
                        "device": str(dev),
                        "host_ref_s": prob.t_ref.get(op),
                        "setup_s": prob.t_setup,
                    }
                    if op == "eigh":
                        row.update(n_occ=prob.n_occ, clusters=[list(c) for c in prob.clusters])
                    elif op == "solve_spd":
                        row["nrhs"] = args.nrhs
                    for path in args.paths:
                        if route == "embed_fp64" and path == "torch":
                            row[path] = {"skipped": "no raw torch op for this route"}
                            continue
                        row[path] = run_path(op, route, path, prob, dev, sync, args)
                        free_device(dev)
                    row["row_wall_s"] = time.perf_counter() - t_row
                    print("RESULT " + json.dumps(row), flush=True)
                    doc["rows"].append(row)
                    dump()
            prob = None
            free_device(dev)
    doc["wall_s"] = time.perf_counter() - t_start
    dump()
    print(table(doc["rows"]))
    if doc["skipped"]:
        print(f"skipped after the {args.deadline:.0f} s deadline: {' '.join(doc['skipped'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
