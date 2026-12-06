"""
Block conjugate gradient for many right-hand sides on matrix-free operators.

``cg_block`` runs R independent preconditioned CG recurrences, one per column
of an (n, R) right-hand side, driven by a single operator application A(P) on
the whole (n, R) block per iteration. For a matrix-free operator, such as a
fused kernel-matrix product, the application is the whole cost, so R solves
cost about as much as one. The Gaussian-process exemplar (trnsci/trnsci#109)
solves (K + σ²I) X = [y, z₁ … z_p] this way: the posterior-mean solve and
every log-det probe solve share each operator application.

Per-iteration math stays on device tensors: converged columns are frozen with
``torch.where`` masks (α = β = 0, X stops changing) and the block keeps its
shape, so each iteration is one fixed-shape launch. The host reads a value
back only every ``check_every`` iterations, to decide whether to stop.

Also here:

- ``cg_block_ir``: fp32 inner ``cg_block`` inside a float64 host refinement
  loop (the same shape as ``gmres_ir``), for kernel matrices with small noise
  (κ ≈ 1e6 and above), where fp32 CG stagnates near 1e-5 relative.
- ``pivoted_cholesky`` / ``pivoted_lowrank_preconditioner``: a rank-k
  partially pivoted Cholesky factor from diagonal and row access only, and
  the (L Lᵀ + shift·I)⁻¹ preconditioner applied with two (n × k) GEMMs.
- ``lanczos_tridiag_from_cg`` / ``slq_logdet``: Lanczos tridiagonals from the
  CG coefficients, and stochastic Lanczos quadrature for log det(A) (#97).
"""

from __future__ import annotations

import importlib
import math
import os
from collections.abc import Callable

import numpy as np
import torch

from .factor import _restore, _to_fp32
from .nki.dispatch import (
    _fp64_host_device,
    _fp64_host_guard,
    _refuse_device_fp64,
    _warn_fp64_host_once,
)

_HOST = torch.device("cpu")


def _as_block_op(A, dtype) -> Callable[[torch.Tensor], torch.Tensor]:
    """Return a callable on (n, R) blocks for a tensor or callable A."""
    if callable(A):
        return A
    A = A.to(dtype)
    return lambda V: A @ V


# ── Reductions over n: fixed order, independent of the LNC split (#128) ──────
#
# Device aten reductions over n (``sum``, ``vector_norm``, matmul) add in an
# order that depends on how the compiler splits the work across logical
# cores: on Trn2 at n = 1e5, R = 33, ``(X * Y).sum(0)`` differs by 4.9e-4
# between LNC=1 and LNC=2 (bitwise reproducible within one LNC), and the GP
# posterior mean by 4.5e-4. Elementwise ops are bitwise equal across LNC. So:
#
# - ``"pairwise"`` (default): zero-pad the rows to m · 2^L (m ≤ 64; zeros are
#   exact for sums), fold with L elementwise adds of contiguous halves
#   (t[:h] + t[h:]) on the device, which is a fixed pairwise tree that only
#   depends on n, then D2H the (m, R) leaves and sum them in float64 on the
#   host. About 2x more accurate than the device sum.
# - ``"host64"``: D2H the whole (n, R) elementwise product (or X itself for a
#   norm) and reduce in float64 on the host. More accurate than pairwise
#   (rel 3e-8 for a dot, set by the fp32 product; 1e-10 for a norm), also
#   LNC-invariant, but one full (n, R) D2H per reduction.
# - ``"ff"`` (trnsci/trnsci#169): trnblas.fp64's double-word (float-float)
#   reductions, ``fp64.dot(accumulate="accurate")`` and ``fp64.nrm2``: exact
#   TwoProd products, AccurateDWPlusDW lanes on the device in a fixed order
#   that depends on n only, then an exactly rounded host sum of the 1024 fp32
#   chunk partials. 52-53 bits on CG vectors at n = 1e5 to 1e7 on Trn2 (the
#   fp32 product of host64 caps it near 30-38 bits), and LNC-invariant by the
#   kernels' construction. The trnblas CPU reference issues the kernels' fp32
#   operations one for one, so host and device give the same bits.
# - ``"exact"``: trnblas.fp64's integer-limb arm, ``dot(accumulate="exact")``:
#   the exactly rounded value of Σ xᵢ yᵢ (unique, so the same bits on any
#   backend and LNC), with an exact host fallback for terms outside the
#   device's 126-bit window. Norms are √(exact Σ xᵢ²).
# - ``"auto"``: ``"host64"`` for n < ``_FF_AUTO_MIN_N`` rows, else ``"ff"``.
# - ``"device"``: the previous device reductions (fastest; LNC-dependent).
#   Kept for performance comparison.
#
# ``reduction=None`` reads ``TRNSOLVER_CG_REDUCTION``; unset, ``cg_block``
# and the preconditioner take ``"pairwise"`` and ``cg`` / ``gmres`` take
# ``"auto"`` (``iterative._CG_DEFAULT`` / ``_GMRES_DEFAULT``).
# The pairwise / host64 / ff / exact results are a few-element host
# reduction, so every call is one small D2H (a host sync) and one (R,) upload.
_REDUCTIONS = ("pairwise", "host64", "device", "ff", "exact", "auto")
_FOLD_LEAF = 64  # fold until at most this many rows remain (then host fp64)
_QTV_BLOCK = 128  # rows per block of the blocked Qᵀ V (one 128-row contraction)

# "auto" threshold (trnsci/trnsci#169). Trn2 window 8, ``cg`` ms per
# iteration (89 iterations in every mode), host64 / ff: 7.53 / 7.96 at 1e5,
# 10.64 / 10.86 at 2e5, 14.78 / 14.78 at 3e5, 22.21 / 22.05 at 5e5, 36.87 /
# 35.60 at 1e6. Parity is at 3e5; ff is faster above, host64 0.2-0.4 ms
# faster below. (Window 7, per ``_inner`` call, had put the crossover near
# 5e5.) ff also gives about 2x host64's correct bits at every n (44-53
# against 18-29 on fp32 CG vectors). ``TRNSOLVER_REDUCTION_FF_MIN_N``
# overrides it (read per solve).
_FF_AUTO_MIN_N = 300_000
_FF_MIN_N_ENV = "TRNSOLVER_REDUCTION_FF_MIN_N"

# ``cg_block``'s default stays "pairwise" until trnblas#142 (column-batched
# ``dot_cols`` / ``nrm2_cols``) lands. "auto" launches one trnblas reduction
# per column, and on Trn2 in window 8 (R = 33, ms per iteration) it was +28%
# against pairwise at n = 1e5 (68.0 vs 53.2, host64) and +16% at 1e6 (553
# vs 477, ff). Re-time once trnblas#142 is in, then revisit.
_CG_BLOCK_DEFAULT = "pairwise"


def _reduction_mode(
    reduction: str | None,
    env: str = "TRNSOLVER_CG_REDUCTION",
    default: str = _CG_BLOCK_DEFAULT,
) -> str:
    """Resolve ``reduction=...``; ``None`` reads the ``env`` variable (else ``default``)."""
    if reduction is None:
        reduction = os.environ.get(env, "").strip().lower() or default
    if reduction not in _REDUCTIONS:
        raise ValueError(f"reduction must be one of {_REDUCTIONS}; got {reduction!r}")
    return reduction


def _ff_min_n() -> int:
    """Rows from which ``reduction="auto"`` takes ``"ff"`` (env override, else 3e5)."""
    v = os.environ.get(_FF_MIN_N_ENV, "").strip()
    if not v:
        return _FF_AUTO_MIN_N
    try:
        f = float(v)
    except ValueError:
        f = -1.0
    if not (math.isfinite(f) and f >= 0 and f == int(f)):
        raise ValueError(f"{_FF_MIN_N_ENV} must be a non-negative integer (e.g. 3e5); got {v!r}")
    return int(f)


def _resolve_reduction(reduction: str, n: int) -> str:
    """``"auto"`` → ``"host64"`` for n < ``_ff_min_n()`` rows, else ``"ff"``.

    The policy depends on n only (not on the device), so a given n takes
    the same mode on the host and on the device. Other modes pass through.
    """
    if reduction != "auto":
        return reduction
    return "ff" if n >= _ff_min_n() else "host64"


def _qtv_mode(reduction: str) -> str:
    """The mode of the projected preconditioner's Qᵀ V for a ``reduction``.

    Qᵀ V is k · R dots (33,792 at the GP exemplar's k = 1024, R = 33), and
    a preconditioner needs a fixed order, not 53 bits: an error in M slows
    CG down but does not move the solution it converges to. So ``"ff"``,
    ``"exact"`` and ``"auto"`` take the ``"pairwise"`` blocked product, which
    is LNC-invariant too.
    """
    return reduction if reduction in ("pairwise", "host64", "device") else "pairwise"


# ── fp64-class reductions from trnblas.fp64 (trnsci/trnsci#169) ──────────────


def _fp64_module():
    try:
        fp64 = importlib.import_module("trnblas.fp64")
    except ImportError as exc:  # trnblas < 0.14 has no fp64 module
        raise ImportError(
            'reduction="ff" / "exact" / "auto" need trnblas >= 0.16 (trnblas.fp64); '
            "pip install 'trnblas>=0.16'"
        ) from exc
    return fp64


def _flat_real(u: torch.Tensor) -> torch.Tensor:
    """u as a 1-D real vector: complex entries as (re, im) pairs."""
    if u.is_complex():
        return torch.view_as_real(u.contiguous()).reshape(-1)
    return u.reshape(-1)


def _is_wide(u: torch.Tensor) -> bool:
    return u.dtype in (torch.float64, torch.complex128)


def _ff_dot(u: torch.Tensor, v: torch.Tensor, exact: bool = False) -> float:
    """Re(uᴴ v) by ``trnblas.fp64.dot`` (``"ff"``; ``exact``: the integer arm).

    float32 / complex64 operands (the device's working dtypes) go to the
    trnblas kernels on the device, or to their bit-for-bit CPU reference on
    the host. A complex pair is the real dot of the (re, im) pairs, one
    reduction of length 2n. float64 / complex128 operands (host only: device
    float64 is moved to the host by the fp64 policy) are already float64
    data, for which float-float would lose about 5 bits, so ``"ff"`` reduces
    them in float64 as ``"host64"`` does and ``"exact"`` takes
    ``trnblas.fp64.exact_dot`` (exactly rounded).
    """
    fp64 = _fp64_module()
    ur, vr = _flat_real(u), _flat_real(v)
    if not exact:
        if _is_wide(u) or _is_wide(v):
            u64 = ur.to(device=_HOST, dtype=torch.float64)
            return float((u64 * vr.to(device=_HOST, dtype=torch.float64)).sum())
        return float(fp64.dot(ur, vr, accumulate="accurate"))
    try:
        if not (_is_wide(u) or _is_wide(v)):
            try:
                # An out-of-range product makes the reference's limb split
                # warn before it raises; the fallback below handles it.
                with np.errstate(invalid="ignore", over="ignore"):
                    return float(fp64.dot(ur, vr, accumulate="exact"))
            except OverflowError:
                # A product beyond the fp32 TwoProd range (|uᵢ vᵢ| ~ 2^128):
                # the same exactly rounded value from the float64 data.
                pass
        return float(
            fp64.exact_dot(
                ur.to(device=_HOST, dtype=torch.float64), vr.to(device=_HOST, dtype=torch.float64)
            )
        )
    except ValueError:
        # The exact path refuses inf / nan input; as in the float-float
        # reductions, inf or nan in gives nan out.
        if bool(torch.isfinite(ur).all()) and bool(torch.isfinite(vr).all()):
            raise
        return math.nan


def _ff_norm(u: torch.Tensor, exact: bool = False) -> float:
    """‖u‖₂: ``trnblas.fp64.nrm2`` (``"ff"``; power-of-two scaled per chunk,
    so no overflow) or √(exact Σ uᵢ²) (``exact``). float64 data as in ``_ff_dot``."""
    if exact:
        try:
            return math.sqrt(_ff_dot(u, u, True))
        except OverflowError:  # Σ uᵢ² beyond float64 (float64 data only)
            return math.inf
    if _is_wide(u):
        w = torch.complex128 if u.is_complex() else torch.float64
        return float(torch.linalg.vector_norm(u.reshape(-1).to(device=_HOST, dtype=w)))
    return float(_fp64_module().nrm2(_flat_real(u)))


def _cols_real(X: torch.Tensor) -> torch.Tensor:
    """(n, R) X as a real operand whose column j is ``_flat_real(X[:, j])``:
    X itself if real; complex columns as interleaved (re, im) pairs, (2n, R)."""
    if not X.is_complex():
        return X
    n, R = X.shape
    return torch.view_as_real(X.contiguous()).transpose(1, 2).reshape(2 * n, R)


def _ff_cols(X: torch.Tensor, Y: torch.Tensor | None, exact: bool) -> torch.Tensor:
    """Per-column ``_ff_dot(X[:, j], Y[:, j])`` (or ``_ff_norm(X[:, j])`` for
    Y None) as a float64 host (R,) tensor.

    With trnblas >= 0.16 (trnsolver#159) float32 / complex64 blocks go through
    ``trnblas.fp64.dot_cols`` / ``nrm2_cols``: all R columns in one kernel
    launch and one download, column j bitwise equal to its own ``dot`` /
    ``nrm2`` (trnblas#145), so to the per-column loop. Complex columns are
    the (re, im) interleave ``_flat_real`` gives each column. The loop
    (``_ff_cols_loop``) stays for float64 data, for trnblas without the
    column ops, and for an exact block with a column the batched exact arm
    refuses (inf / nan, or a product beyond the fp32 TwoProd range), whose
    per-column fallbacks it carries.
    """
    fp64 = _fp64_module()
    wide = _is_wide(X) or (Y is not None and _is_wide(Y))
    if wide or not hasattr(fp64, "dot_cols"):
        return _ff_cols_loop(X, Y, exact)
    Xr = _cols_real(X)
    if not exact:
        out = fp64.nrm2_cols(Xr) if Y is None else fp64.dot_cols(Xr, _cols_real(Y))
        return out.to(device=_HOST, dtype=torch.float64)
    try:
        # As in _ff_dot: an out-of-range product makes the reference's limb
        # split warn before it raises.
        with np.errstate(invalid="ignore", over="ignore"):
            d = fp64.dot_cols(Xr, Xr if Y is None else _cols_real(Y), accumulate="exact")
    except (OverflowError, ValueError):
        return _ff_cols_loop(X, Y, exact)
    d = d.to(device=_HOST, dtype=torch.float64)
    if Y is None:
        # math.sqrt, as the loop takes: torch's float64 sqrt need not be
        # correctly rounded on every host (Linux CI differed in the last bit).
        return torch.tensor([math.sqrt(v) for v in d.tolist()], dtype=torch.float64)
    return d


def _ff_cols_loop(X: torch.Tensor, Y: torch.Tensor | None, exact: bool) -> torch.Tensor:
    """``_ff_cols`` one column at a time: one transposing copy makes the
    columns contiguous (a copy is exact), then one trnblas reduction per
    column, each in the fixed order of its own n (3R launches and host syncs
    per block-CG iteration)."""
    Xt = X.T.contiguous()
    Yt = None if Y is None else Y.T.contiguous()
    R = Xt.shape[0]
    if Yt is None:
        vals = [_ff_norm(Xt[j], exact) for j in range(R)]
    else:
        vals = [_ff_dot(Xt[j], Yt[j], exact) for j in range(R)]
    return torch.tensor(vals, dtype=torch.float64)


def _fold_plan(n: int, leaf: int = _FOLD_LEAF) -> tuple[int, int]:
    """(levels L, leaves m) with m = ceil(n / 2^L) ≤ ``leaf``."""
    lev = 0
    while -(-n >> lev) > leaf:
        lev += 1
    return lev, -(-n >> lev)


def _fold_host64(t: torch.Tensor, leaf: int = _FOLD_LEAF) -> torch.Tensor:
    """Σ over dim 0 by a fixed pairwise tree: device halvings, then host float64.

    Only elementwise adds of contiguous halves run on ``t``'s device; the
    tree depends on ``t.shape[0]`` alone, not on how the device splits work.
    Returns a float64 host tensor of shape ``t.shape[1:]``.
    """
    n = t.shape[0]
    lev, m = _fold_plan(n, leaf)
    npad = m << lev
    if npad != n:
        t = torch.cat([t, t.new_zeros((npad - n, *t.shape[1:]))], 0)
    for _ in range(lev):
        h = t.shape[0] // 2
        t = t[:h] + t[h:]
    return t.to(device=_HOST, dtype=torch.float64).sum(dim=0)


def _real_prod(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """Elementwise Re(conj(x) y) (real dtype)."""
    if X.is_complex():
        return X.real * Y.real + X.imag * Y.imag
    return X * Y


def _cdot(X: torch.Tensor, Y: torch.Tensor, reduction: str = "pairwise") -> torch.Tensor:
    """Column-wise inner products Re(xⱼᴴ yⱼ), shape (R,), on X's device."""
    reduction = _resolve_reduction(reduction, X.shape[0])
    if reduction in ("ff", "exact"):
        rdtype = X.real.dtype if X.is_complex() else X.dtype
        return _ff_cols(X, Y, reduction == "exact").to(device=X.device, dtype=rdtype)
    if reduction == "device":
        s = (X.conj() * Y).sum(dim=0) if X.is_complex() else (X * Y).sum(dim=0)
        return s.real if s.is_complex() else s
    P = _real_prod(X, Y)
    if reduction == "host64":
        s = P.to(device=_HOST, dtype=torch.float64).sum(dim=0)
    else:
        s = _fold_host64(P)
    return s.to(device=P.device, dtype=P.dtype)


def _col_norm(X: torch.Tensor, reduction: str = "pairwise") -> torch.Tensor:
    """Column 2-norms ‖xⱼ‖, shape (R,), real dtype, on X's device."""
    reduction = _resolve_reduction(reduction, X.shape[0])
    if reduction == "device":
        return torch.linalg.vector_norm(X, dim=0)
    rdtype = X.real.dtype if X.is_complex() else X.dtype
    if reduction in ("ff", "exact"):
        return _ff_cols(X, None, reduction == "exact").to(device=X.device, dtype=rdtype)
    if reduction == "host64":
        X64 = X.to(device=_HOST, dtype=torch.complex128 if X.is_complex() else torch.float64)
        s = torch.linalg.vector_norm(X64, dim=0)
    else:
        s = _fold_host64(_real_prod(X, X)).sqrt()
    return s.to(device=X.device, dtype=rdtype)


def _pad_rows(Q: torch.Tensor, b: int = _QTV_BLOCK) -> torch.Tensor:
    """Q (n, k) zero-padded to a multiple of b rows (Q itself if n already is)."""
    n = Q.shape[0]
    npad = -(-n // b) * b
    return Q if npad == n else torch.cat([Q, Q.new_zeros(npad - n, *Q.shape[1:])], 0)


def _cdot_and_norm(X: torch.Tensor, Y: torch.Tensor, reduction: str = "pairwise"):
    """(``_cdot(X, Y)``, ``_col_norm(X)``); ``"pairwise"`` folds both in one pass.

    The two products share one fold and one D2H; each column's result is
    the same as from the separate calls (the fold is column-wise).
    """
    reduction = _resolve_reduction(reduction, X.shape[0])
    if reduction != "pairwise":
        return _cdot(X, Y, reduction), _col_norm(X, reduction)
    R = X.shape[1]
    s = _fold_host64(torch.cat([_real_prod(X, Y), _real_prod(X, X)], 1))
    rdtype = X.real.dtype if X.is_complex() else X.dtype
    out = torch.cat([s[:R], s[R:].sqrt()]).to(device=X.device, dtype=rdtype)
    return out[:R], out[R:]


def _tmatmul(
    Q: torch.Tensor,
    V: torch.Tensor,
    reduction: str = "pairwise",
    *,
    Qpad: torch.Tensor | None = None,
    Q64: torch.Tensor | None = None,
) -> torch.Tensor:
    """Qᵀ V for tall Q (n, k) and V (n, R): a reduction over n (#128, #117).

    - ``"pairwise"``: Q and V zero-padded to m blocks of ``_QTV_BLOCK`` rows
      (``Qpad``: Q already padded by ``_pad_rows``, if at hand), the block
      products V_iᵀ Q_i from one bmm (each a ``_QTV_BLOCK``-row contraction;
      Q's blocks are a plain view, only V is transposed), then the m blocks
      folded as in ``_fold_host64``, down to at most 4 before the host float64
      sum, which keeps the D2H to 4 · R · k values.
    - ``"host64"``: Qᵀ V in float64 on the host (``Q64``: Q as float64 on the
      host, if at hand); one (n, R) D2H.
    - ``"device"``: ``Q.T @ V``.
    - ``"ff"``, ``"exact"``, ``"auto"``: as ``"pairwise"`` (see ``_qtv_mode``).

    The result is (k, R), in V's dtype on V's device.
    """
    reduction = _qtv_mode(reduction)
    if reduction == "device":
        return Q.T @ V
    if reduction == "host64":
        Q64 = Q.to(device=_HOST, dtype=torch.float64) if Q64 is None else Q64
        c = Q64.T @ V.to(device=_HOST, dtype=torch.float64)
        return c.to(device=V.device, dtype=V.dtype)
    b = _QTV_BLOCK
    Qpad = _pad_rows(Q, b) if Qpad is None else Qpad
    npad, k = Qpad.shape
    m, R = npad // b, V.shape[1]
    Vt = _pad_rows(V, b).reshape(m, b, R).transpose(1, 2).contiguous()  # (m, R, b)
    parts = torch.bmm(Vt, Qpad.view(m, b, k))  # (m, R, k): V_iᵀ Q_i
    c = _fold_host64(parts, leaf=4).T.contiguous()
    return c.to(device=V.device, dtype=V.dtype)


@_fp64_host_guard("cg_block")
@torch.compiler.disable
def cg_block(
    A: torch.Tensor | Callable,
    B: torch.Tensor,
    M: torch.Tensor | Callable | None = None,
    *,
    tol: float = 1e-6,
    maxiter: int | None = None,
    check_every: int = 10,
    X0: torch.Tensor | None = None,
    return_coeffs: bool = False,
    reduction: str | None = None,
) -> tuple[torch.Tensor, dict]:
    """Column-batched preconditioned CG for A X = B (A SPD), one A(P) per iteration.

    Args:
        A: SPD operator. A callable on an (n, R) block returning A @ block, or
            a dense (n, n) tensor (cast to B's dtype, applied as ``A @ V``).
            The callable is always given the full (n, R) block, converged
            columns included, so every call has the same shape.
        B: Right-hand sides (n, R), or a single (n,) vector (X is then (n,)).
        M: Optional preconditioner applying ≈ A⁻¹: a callable on (n, R)
            blocks, or a tensor applied as ``M @ V``. ``pivoted_lowrank_
            preconditioner`` returns a suitable callable.
        tol: Per-column convergence ‖rⱼ‖ ≤ tol · ‖bⱼ‖ on the recurrence
            residual (unpreconditioned 2-norm).
        maxiter: Iteration cap (default 10 n, as in scipy).
        check_every: Read the convergence state back to the host (one sync)
            every this many iterations; between checks nothing is read back.
            Columns still freeze on the exact iteration they converge, so
            this only changes how many extra (all-frozen) iterations can run
            after the last column converges, never the solution.
        X0: Initial guess (n, R) or (n,). Costs one extra operator call.
        return_coeffs: Also return the per-column CG coefficients α and β
            (for ``lanczos_tridiag_from_cg`` and stochastic log-det).
        reduction: How inner products and norms reduce over n (#128).
            ``"pairwise"`` (default): a fixed pairwise tree of elementwise
            adds on the device, finished in float64 on the host, so the
            result does not depend on the device's LNC split (bitwise equal
            at LNC=1 and LNC=2). :func:`cg` defaults to ``"auto"``, but here
            ``"auto"`` launches one trnblas reduction per column and was 28%
            (n = 1e5) and 16% (n = 1e6) slower per iteration than
            ``"pairwise"`` at R = 33 on Trn2, so the default stays until
            trnblas#142 batches the columns. ``"host64"``: the whole (n, R) product is
            copied to the host and reduced in float64 (on the device its
            accuracy is set by the fp32 product; one (n, R) D2H per
            reduction). ``"device"``: plain device sums (the
            previous behaviour; fastest, but at n = 1e5 the sums differ
            between LNC=1 and LNC=2 by about 5e-4). ``"ff"``: trnblas.fp64's
            double-word reductions (``fp64.dot`` / ``fp64.nrm2``, one per
            column), 52-53 bits on CG vectors and LNC-invariant by the
            kernels' fixed order (trnsci/trnsci#169). ``"exact"``: the
            exactly rounded dot from trnblas.fp64's integer arm (measured
            at no more than 1.5x ``"ff"``'s cost through n = 1e6, 3.1x at
            1e7). ``"auto"``: ``"host64"`` below 3e5 rows, ``"ff"`` from
            there (``TRNSOLVER_REDUCTION_FF_MIN_N`` moves the threshold).
            ``"ff"`` / ``"exact"`` / ``"auto"`` need trnblas >= 0.16, whose
            ``fp64.dot_cols`` / ``nrm2_cols`` reduce all R columns in one
            launch (trnsolver#159; the per-column loop remains the fallback).
            ``None`` reads ``TRNSOLVER_CG_REDUCTION``.

    Returns:
        X: Solution, shape and dtype of B (bf16/fp16 computed in fp32).
        info: dict with

        - ``"iterations"`` (int): loop iterations run, which is the number of
          operator calls in the loop.
        - ``"col_iterations"`` (int64 tensor (R,)): iterations column j took
          to converge (or ran before ``maxiter``/breakdown).
        - ``"converged"`` (bool tensor (R,)).
        - ``"residual"`` (tensor (R,)): recurrence ‖rⱼ‖ / ‖bⱼ‖.
        - ``"true_residual"`` (tensor (R,)): ‖bⱼ − A xⱼ‖ / ‖bⱼ‖, from one
          extra operator call at the end. In fp32 the recurrence residual
          drifts below the true one, so report both.
        - ``"breakdown"`` (bool tensor (R,)): pᵀAp ≤ 0 was hit (A not SPD
          for that column, or exhausted precision); the column froze.
        - ``"reduction"`` (str): the reduction mode used (``"auto"``
          resolved to ``"host64"`` or ``"ff"``).
        - with ``return_coeffs``: ``"alpha"``, ``"beta"`` (tensors
          (iterations, R); entries after a column froze are 0, so use the
          first ``col_iterations[j]`` rows of column j) and ``"rz0"``
          (tensor (R,), r₀ᵀ M r₀, the squared norm of the whitened start
          vector).

        Zero columns of B return zero, count as converged at iteration 0,
        and report residual 0.

    Inner products: elementwise products in the working dtype on B's device
    (no float64 on device), reduced as ``reduction`` says. With
    ``"pairwise"`` / ``"host64"`` / ``"ff"`` / ``"exact"`` each reduction
    reads a few values back to the host (two small syncs per iteration;
    ``"ff"`` / ``"exact"`` launch one trnblas reduction per column). Eager-only
    (``torch.compiler.disable``); see :func:`cg` (#41).
    """
    B, orig = _to_fp32(B)
    vector = B.dim() == 1
    if vector:
        B = B.unsqueeze(-1)
    if B.dim() != 2:
        raise ValueError(f"cg_block: B must be (n,) or (n, R), got shape {tuple(B.shape)}")
    if check_every < 1:
        raise ValueError(f"cg_block: check_every must be >= 1, got {check_every}")
    n, R = B.shape
    red = _resolve_reduction(_reduction_mode(reduction, default=_CG_BLOCK_DEFAULT), n)
    if maxiter is None:
        maxiter = 10 * n
    dtype, device = B.dtype, B.device
    rdtype = B.real.dtype if B.is_complex() else dtype
    op = _as_block_op(A, dtype)
    precond = None if M is None else _as_block_op(M, dtype)

    b_norm = _col_norm(B, red)
    nonzero = b_norm > 0
    thresh = tol * b_norm
    if X0 is not None:
        X0 = X0.to(dtype=dtype, device=device)
        X = (X0.unsqueeze(-1) if vector else X0).clone()
        X = torch.where(nonzero, X, torch.zeros_like(X))
        Rr = B - op(X)
    else:
        X = torch.zeros_like(B)
        Rr = B.clone()
    Z = precond(Rr) if precond is not None else Rr
    P = Z.clone()
    rz, r_norm = _cdot_and_norm(Rr, Z, red)
    rz0 = rz.clone()
    active = nonzero & (r_norm > thresh)
    breakdown = torch.zeros(R, dtype=torch.bool, device=device)
    col_iters = torch.zeros(R, dtype=torch.int64, device=device)
    one = torch.ones((), dtype=rdtype, device=device)
    zero = torch.zeros((), dtype=rdtype, device=device)
    alphas: list[torch.Tensor] = []
    betas: list[torch.Tensor] = []

    k = 0
    while k < maxiter:
        if k % check_every == 0 and not bool(active.any()):
            break
        AP = op(P)
        pAp = _cdot(P, AP, red)
        ok = pAp > 0
        breakdown = breakdown | (active & ~ok)
        active = active & ok
        alpha = torch.where(active, rz / torch.where(ok, pAp, one), zero)
        X = X + alpha * P
        Rr = Rr - alpha * AP
        Z = precond(Rr) if precond is not None else Rr
        rz_new, r_norm = _cdot_and_norm(Rr, Z, red)
        rz_ok = rz != 0
        beta = torch.where(active & rz_ok, rz_new / torch.where(rz_ok, rz, one), zero)
        P = torch.where(active, Z + beta * P, P)
        rz = torch.where(active, rz_new, rz)
        col_iters = col_iters + active.to(torch.int64)
        if return_coeffs:
            alphas.append(alpha)
            betas.append(beta)
        active = active & (r_norm > thresh)
        k += 1

    safe_norm = torch.where(nonzero, b_norm, torch.ones_like(b_norm))
    res = torch.where(nonzero, r_norm / safe_norm, torch.zeros_like(b_norm))
    true_res = torch.where(nonzero, _col_norm(B - op(X), red) / safe_norm, torch.zeros_like(b_norm))
    info: dict = {
        "iterations": k,
        "col_iterations": col_iters,
        "converged": ~nonzero | ((res <= tol) & ~breakdown),
        "residual": res,
        "true_residual": true_res,
        "breakdown": breakdown,
        "reduction": red,
    }
    if return_coeffs:
        empty = torch.zeros(0, R, dtype=rdtype, device=device)
        info["alpha"] = torch.stack(alphas) if alphas else empty
        info["beta"] = torch.stack(betas) if betas else empty
        info["rz0"] = rz0
    if vector:
        X = X.squeeze(-1)
    return _restore(X, orig), info


@torch.compiler.disable
def cg_block_ir(
    A: torch.Tensor | Callable,
    B: torch.Tensor,
    A_hi: torch.Tensor | Callable | None = None,
    M: torch.Tensor | Callable | None = None,
    *,
    tol: float = 1e-6,
    inner_tol: float = 1e-4,
    max_outer: int = 10,
    **cg_kwargs,
) -> tuple[torch.Tensor, dict]:
    """Mixed-precision iterative refinement around ``cg_block`` (same shape as ``gmres_ir``).

    Each outer step forms the residual R = B − A_hi(X) in float64 on the
    host, solves A D = R column-scaled in fp32 with ``cg_block`` on the fast
    operator ``A`` (to ``inner_tol``), and adds the correction, X += D, in
    float64. Columns already at ``tol`` get a zero inner right-hand side, so
    they cost nothing extra and stay put.

    Args:
        A: Fast operator for the inner solve: a callable on fp32 (n, R)
            blocks on B's device, or an (n, n) tensor (cast to fp32).
        B: Right-hand sides (n, R) or (n,).
        A_hi: Accurate operator for the outer residual: a callable taking a
            float64 (n, R) host tensor, or an (n, n) tensor (cast to float64
            on the host). Defaults to A in float64: a tensor A is cast, a
            callable A is called on the float64 host block (pass ``A_hi``
            if A cannot take float64 host input).
        M: Preconditioner for the inner solves (see ``cg_block``).
        tol: Outer per-column relative true-residual target (float64).
        inner_tol: ``cg_block`` tolerance for each correction solve.
        max_outer: Maximum number of corrections.
        **cg_kwargs: Passed to ``cg_block`` (``maxiter``, ``check_every``,
            ``reduction``).

    Returns:
        X: float64 solution on the host, shape of B. (fp64 because an fp32
            X cannot hold a 1e-10 relative residual.)
        info: dict with ``"outer_iterations"`` (int, corrections applied),
        ``"inner_iterations"`` (list of int, ``cg_block`` iterations per
        correction), ``"residual_history"`` (float64 tensor (outer + 1, R):
        the true relative residual before each correction and after the
        last one), ``"true_residual"`` (final, (R,)) and ``"converged"``
        (bool (R,)).

    Eager-only (``torch.compiler.disable``); see :func:`cg` (#41).
    """
    if "return_coeffs" in cg_kwargs or "X0" in cg_kwargs:
        raise TypeError("cg_block_ir: return_coeffs and X0 are not supported")
    vector = B.dim() == 1
    Bm = B.unsqueeze(-1) if vector else B
    device = Bm.device
    inner_dtype = torch.complex64 if Bm.is_complex() else torch.float32
    hi_dtype = torch.complex128 if Bm.is_complex() else torch.float64
    B64 = Bm.to(device=_HOST, dtype=hi_dtype)

    A_lo = A if callable(A) else A.to(device=device, dtype=inner_dtype)
    if A_hi is None:
        A_hi = A
    if callable(A_hi):
        hi_fn = A_hi

        def A_hi_op(X):
            return hi_fn(X).to(device=_HOST, dtype=hi_dtype)
    else:
        A64 = A_hi.to(device=_HOST, dtype=hi_dtype)

        def A_hi_op(X):
            return A64 @ X

    b_norm = _col_norm(B64, "host64")  # host float64 already
    nonzero = b_norm > 0
    safe_norm = torch.where(nonzero, b_norm, torch.ones_like(b_norm))
    X = torch.zeros_like(B64)
    history: list[torch.Tensor] = []
    inner_iters: list[int] = []
    for outer in range(max_outer + 1):
        Rr = B64 - A_hi_op(X) if outer > 0 else B64.clone()
        r_norm = _col_norm(Rr, "host64")
        rel = torch.where(nonzero, r_norm / safe_norm, torch.zeros_like(b_norm))
        history.append(rel)
        todo = nonzero & (rel > tol)
        if outer == max_outer or not bool(todo.any()):
            break
        scale = torch.where(todo, r_norm, torch.ones_like(r_norm))
        rhs = torch.where(todo, Rr / scale, torch.zeros_like(Rr))
        D, inner = cg_block(
            A_lo, rhs.to(device=device, dtype=inner_dtype), M, tol=inner_tol, **cg_kwargs
        )
        X = X + D.to(device=_HOST, dtype=hi_dtype) * scale
        inner_iters.append(inner["iterations"])

    info = {
        "outer_iterations": len(inner_iters),
        "inner_iterations": inner_iters,
        "residual_history": torch.stack(history),
        "true_residual": history[-1],
        "converged": ~nonzero | (history[-1] <= tol),
    }
    return (X.squeeze(-1) if vector else X), info


def pivoted_cholesky(
    diag_fn: Callable[[], torch.Tensor],
    rows_fn: Callable[[torch.Tensor], torch.Tensor],
    rank: int,
    *,
    tol: float = 0.0,
    block: int = 1,
    sub_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    relax: float = 1.0,
    pad_rows: bool = False,
) -> torch.Tensor:
    """Greedy partially pivoted Cholesky, K ≈ L Lᵀ, from diagonal and row access.

    Each step adds the pivot i with the largest remaining diagonal of the
    Schur complement and the column l = (K[:, i] − L Lᵢᵀ) / √dᵢ. Total K
    access is the diagonal plus the requested rows; no n × n matrix is
    formed.

    ``block`` > 1 batches the work (#114). A round takes the ``block``
    largest remaining diagonals as candidates and runs greedy pivoted
    Cholesky on their exact c × c Schur complement, accepting a candidate
    only while its remaining diagonal is at least ``relax`` times the
    largest remaining diagonal outside the round (which can only have
    shrunk since the round began). With ``relax=1`` that is exactly the
    pivot the one-row-per-step algorithm takes, so ``block`` changes the
    number of ``rows_fn`` calls, not the pivots (up to ties and rounding).
    The accepted pivots' rows then come from one ``rows_fn`` call, their
    Schur rows from one (j × m) · (m × n) GEMM and the new columns from one
    triangular solve, so a matrix-free K (a device kernel evaluation) sees
    one large launch per round instead of one row per pivot.

    The c × c candidate block comes from ``sub_fn(idx)`` when given (cheap:
    c² kernel entries), so ``rows_fn`` is only asked for accepted pivots.
    Without it, ``rows_fn`` is asked for all c candidate rows and the
    rejected ones are wasted. On smooth kernels the largest diagonals
    cluster in space, so strict greedy (``relax=1``) accepts few of them
    per round; ``relax`` < 1 (e.g. 0.5) accepts more at a small cost in
    approximation quality per pivot.

    How many pivots a round accepts depends on the values of K, so a
    device ``rows_fn`` that compiles one kernel per shape (a NEFF per
    ``len(idx)``) compiles in almost every round, and a pre-warm with other
    data cannot reach those shapes (trnsci/trnsci#109: 57 compiles in 63
    calls at n = 1e6). ``pad_rows=True`` pads every ``rows_fn`` index set to
    a power of two (at most ``block``) by repeating its last index and drops
    the extra rows, so ``rows_fn`` sees at most ⌈log₂ block⌉ + 1 shapes,
    whatever the data. The factor is unchanged.

    The arithmetic (Schur rows, the new columns and the diagonal update)
    runs in float64 on the host, whatever device ``rows_fn`` returns on, so
    the factor does not depend on how a device reduces (the LNC split).

    Args:
        diag_fn: ``diag_fn() -> (n,)``, the diagonal of K (PSD; without any
            noise / shift term).
        rows_fn: ``rows_fn(idx) -> (len(idx), n)``, rows ``idx`` of K, any
            device and floating dtype. ``idx`` is an int64 host tensor of
            at most ``block`` indices, distinct unless ``pad_rows``.
        rank: Maximum rank k.
        tol: Stop early when the trace of the remaining Schur complement is
            at most ``tol · trace(K)``. Also stops when the largest remaining
            diagonal reaches roundoff (n · eps · max diag), so a rank-r K
            gives at most r columns.
        block: Candidates per round (default 1: one row per pivot, the
            original behaviour).
        sub_fn: Optional ``sub_fn(idx) -> (len(idx), len(idx))``, the
            submatrix K[idx][:, idx].
        relax: Acceptance factor in (0, 1] for candidates after the first
            of a round (the first is always the global greedy pivot).
        pad_rows: Pad each ``rows_fn`` call to a power-of-two number of
            indices (capped at ``block``) by repeating the last one, so a
            shape-compiled ``rows_fn`` sees a few data-independent shapes.
            Costs up to 2x the rows per call; default False.

    Returns:
        L: (n, k) with k ≤ rank, in the diagonal's dtype and on its device.
    """
    if int(block) < 1:
        raise ValueError(f"pivoted_cholesky: block must be >= 1, got {block}")
    if not 0 < relax <= 1:
        raise ValueError(f"pivoted_cholesky: relax must be in (0, 1], got {relax}")
    d_in = diag_fn()
    # float64 policy: the build runs in float64 on the host for every input
    # (#117), so a float64 diagonal on the neuron device needs no host route
    # here; `_fp64_host_guard` cannot see the tensors behind the callables, so
    # TRNSOLVER_REQUIRE_NKI is applied here (NotImplementedError).
    _refuse_device_fp64("pivoted_cholesky", (d_in,), {})
    out_dtype, out_device = d_in.dtype, d_in.device
    d = d_in.detach().to(device=_HOST, dtype=torch.float64).clone()
    n = d.shape[0]
    rank = min(int(rank), n)
    # Lt[m] is column m of L: rows of Lt are contiguous, so appending a
    # column and the (j × m) · (m × n) Schur GEMM are both stride-1.
    Lt = torch.zeros(rank, n, dtype=torch.float64)
    trace0 = float(d.sum())
    floor = n * torch.finfo(out_dtype).eps * float(d.max()) if n else 0.0
    chosen = torch.zeros(n, dtype=torch.bool)

    def host64(T, *shape):
        return T.detach().reshape(*shape).to(device=_HOST, dtype=torch.float64)

    cap = int(block)

    def rows(idx):  # (len(idx), n) float64 host rows of K, via padded calls when pad_rows
        j = idx.numel()
        if not pad_rows:
            return host64(rows_fn(idx), j, n)
        jp = min(1 << (j - 1).bit_length(), cap)  # j <= block always
        if jp > j:
            idx = torch.cat([idx, idx[-1:].expand(jp - j)])
        return host64(rows_fn(idx), jp, n)[:j]

    m = 0
    while m < rank:
        rem = float(d.sum())
        live = int((d > floor).sum())
        if live == 0 or rem <= tol * trace0:
            break
        c = min(int(block), live)
        if c < live:
            top = torch.topk(d, c + 1)
            cand, outside = top.indices[:c], relax * float(top.values[c])
        else:
            cand, outside = torch.topk(d, c).indices, 0.0
        Lc = Lt[:m, cand]  # (m, c): L at the candidates
        if sub_fn is not None:
            K_c = None
            Scc = host64(sub_fn(cand), c, c) - Lc.T @ Lc
        else:
            K_c = rows(cand)
            Scc = K_c[:, cand] - Lc.T @ Lc
        # Greedy pivoted Cholesky on the c × c Schur block of the candidates.
        Scc = (Scc + Scc.T) / 2
        Sw = Scc.clone()
        taken = torch.zeros(c, dtype=torch.bool)
        order: list[int] = []
        while len(order) < min(c, rank - m):
            rdiag = torch.diagonal(Sw)
            p = int(torch.argmax(torch.where(taken, -math.inf, rdiag)))
            dp = float(rdiag[p])
            # The first candidate is the global greedy pivot; later ones must
            # still beat (relax times) everything outside the round.
            if dp <= floor or (order and dp < outside):
                break
            col = Sw[:, p] / math.sqrt(dp)
            Sw -= torch.outer(col, col)
            taken[p] = True
            order.append(p)
        if not order:  # pragma: no cover - roundoff: the largest Schur diagonal is not positive
            break
        perm = torch.tensor(order, dtype=torch.int64)
        C, bad = torch.linalg.cholesky_ex(Scc[perm][:, perm])
        if int(bad) > 0:  # pragma: no cover - rounding: keep the leading positive-definite pivots
            perm, C = perm[: int(bad) - 1], C[: int(bad) - 1, : int(bad) - 1]
            if perm.numel() == 0:
                break
        piv = cand[perm]
        K_p = K_c[perm] if K_c is not None else rows(piv)
        S = K_p - Lt[:m, piv].T @ Lt[:m] if m else K_p  # Schur rows of the pivots
        Lnew = torch.linalg.solve_triangular(C, S, upper=False)  # (j, n)
        # Honour tol pivot by pivot: keep pivot r only if the trace before it is above tol.
        after = rem - torch.cumsum((Lnew * Lnew).sum(1), 0)
        keep = 1 + int((after[:-1] > tol * trace0).sum())
        Lnew, piv = Lnew[:keep], piv[:keep]
        chosen[piv] = True
        Lnew[:, chosen] = 0.0
        Lnew[:, piv] = C[:keep, :keep].T
        Lt[m : m + keep] = Lnew
        d = torch.clamp(d - (Lnew * Lnew).sum(0), min=0)
        d[chosen] = 0.0
        m += keep
    return Lt[:m].T.contiguous().to(dtype=out_dtype, device=out_device)


def _gram_basis(L64: torch.Tensor, G: torch.Tensor, shift: float):
    """Orthonormal Q (n × k') and λ (k',) with L Lᵀ ≈ Q diag(λ) Qᵀ, float64 host.

    From the Gram matrix G = Lᵀ L (already formed for the k × k factor):
    G = V diag(λ) Vᵀ and Q = L V λ^(-1/2), one (n × k) · (k × k) GEMM, no
    n × k QR. Directions with λ ≤ 1e-6 · shift are dropped: the
    preconditioner applies 1/(λ + s) ≈ 1/s there, as it does off L's range,
    so dropping them changes it by at most 1e-6 relative, and it bounds the
    Gram loss of orthogonality, about eps · λ_max / λ_min. The two-pass
    apply tolerates a loss far above fp32 roundoff (it enters at second
    order); above 1e-6 one more Gram pass restores Q to float64
    orthogonality and rediagonalises.
    """
    eps = torch.finfo(torch.float64).eps
    lam, V = torch.linalg.eigh(G)
    keep = lam > 1e-6 * shift
    lam, V = lam[keep], V[:, keep]
    if lam.numel() == 0:
        return L64.new_zeros(L64.shape[0], 0), lam
    Q = L64 @ (V / lam.sqrt())
    if eps * float(lam.max() / lam.min()) > 1e-6:
        lam1, V1 = torch.linalg.eigh(Q.T @ Q)
        Q = Q @ (V1 / lam1.sqrt())
        T = lam1.sqrt()[:, None] * V1.T  # Q_old = Q_new T
        lam, V2 = torch.linalg.eigh((T * lam) @ T.T)
        Q = Q @ V2
    return Q, lam


class PivotedLowRankPreconditioner:
    """Applies (L Lᵀ + shift·I)⁻¹ to (n,) vectors or (n, R) blocks.

    By the low-rank-plus-diagonal inverse identity,
    (L Lᵀ + s I)⁻¹ V = (1/s) (V − L (s I_k + Lᵀ L)⁻¹ Lᵀ V)
    = (1/s) (V − W (Wᵀ V)) with W = L C⁻ᵀ, C Cᵀ = s I_k + Lᵀ L.
    The k × k Cholesky factor C and W are built once, in float64 on the host;
    each application is two (n × k) GEMMs.

    Precision. W Wᵀ has eigenvalues λ/(λ + s), within s/λ of 1 along the
    directions L captures, so V − W (Wᵀ V) cancels: in fp32 the result errs
    by about u·√k/s against a true value of about 1/λ, i.e. the applied
    operator is wrong by a factor up to u·√k·λ/s along those directions.
    For a GP with noise s = 1e-3 that breaks preconditioned CG outright
    (no convergence in 150 iterations where fp64 needs 20). ``apply`` picks:

    - ``"host64"``: apply in float64 on the host and return V's dtype and
      device (one (n, R) round trip per application);
    - ``"native"``: W in L's dtype on L's device (fast; accurate only while
      u·√k·λ_max/s ≪ 1, e.g. float64 L);
    - ``"projected"`` (#114): in L's dtype on L's device, stable in fp32.
      With L = Q Σ Gᵀ (Q orthonormal, built once in float64 on the host),
      (L Lᵀ + s I)⁻¹ V = Q (Σ² + s I)⁻¹ Qᵀ V + (I − Q Qᵀ) V / s. The
      cancellation is all in the projection (I − Q Qᵀ) V, so it is applied
      twice (Y = V − Q (QᵀV), then Y − Q (QᵀY), folded with the diagonal
      term into four (n × k) GEMMs). One pass leaves an error of about
      u·√k·‖V‖ along Q, which the 1/s weight blows up; the second pass
      takes that out, so what is left is an error orthogonal to Q, which
      perturbs the preconditioner only to second order. No host round
      trip; the (k,) diagonal stays on the device too. The two Qᵀ V
      reductions over n follow ``reduction`` (as in ``cg_block``; default
      ``"pairwise"``: blocked 128-row products, folded in a fixed order and
      finished in float64 on the host, so the apply does not depend on the
      LNC split, #128); the products by Q contract over k only. Under
      ``"ff"``, ``"exact"`` and ``"auto"`` the Qᵀ V products are
      ``"pairwise"``: a preconditioner needs a fixed order, not 53 bits.
    - ``"auto"`` (default): ``"native"`` for float64 L, else ``"host64"``.
      A float64 L on the neuron device takes ``"host64"`` under backend
      ``"auto"`` (device aten computes float64 at fp32 precision; one
      UserWarning), unless ``TRNSOLVER_FP64_ON_DEVICE=1``.

    Attributes:
        L: (n, k) low-rank factor.
        shift: s > 0.
        W: (n, k) whitened factor L C⁻ᵀ (float64 host for ``"host64"``;
            None for ``"projected"``).
        Q, g: ``"projected"`` only: the (n, k) orthonormal basis of L's
            columns and the (k,) weights s / (σ² + s), in L's dtype on L's
            device.
        apply: the resolved mode.
        reduction: the resolved ``reduction`` (used by ``"projected"``).
    """

    def __init__(
        self,
        L: torch.Tensor,
        shift: float,
        *,
        apply: str = "auto",
        reduction: str | None = None,
    ):
        shift = float(shift)
        if not shift > 0:
            raise ValueError(f"PivotedLowRankPreconditioner: shift must be > 0, got {shift}")
        if apply not in ("auto", "host64", "native", "projected"):
            raise ValueError(
                f"apply must be 'auto', 'host64', 'native' or 'projected', got {apply!r}"
            )
        _refuse_device_fp64("PivotedLowRankPreconditioner", (L,), {})
        self.reduction = _reduction_mode(reduction)
        orig_apply = apply
        if apply == "auto":
            apply = "native" if L.dtype == torch.float64 else "host64"
        if (
            apply in ("native", "projected")
            and L.dtype == torch.float64
            and (orig_apply == "auto" or apply == "projected")
            and _fp64_host_device((L,), {}) is not None
        ):
            # float64 policy: device aten computes a float64 L at fp32
            # precision, so under backend "auto" a device-resident float64 L
            # applies on the host instead ("auto" and "projected"; an explicit
            # "native" is the caller's fp32-precision choice).
            _warn_fp64_host_once("PivotedLowRankPreconditioner")
            apply = "host64"
        self.apply = apply
        self.L = L
        self.shift = shift
        L64 = L.to(device=_HOST, dtype=torch.float64)
        k = L64.shape[1]
        G = L64.T @ L64
        C = torch.linalg.cholesky(shift * torch.eye(k, dtype=torch.float64) + G)
        self._C = C
        self.Q = self.g = self.W = None
        self._Qpad = self._Q64 = None
        if apply == "projected":
            Q, lam = _gram_basis(L64, G, shift)
            if _qtv_mode(self.reduction) == "pairwise":
                # Q zero-padded to whole row blocks for the fixed-order Qᵀ V;
                # .Q is a view of it (no second copy).
                self._Qpad = _pad_rows(Q).to(device=L.device, dtype=L.dtype)
                self.Q = self._Qpad[: Q.shape[0]]
            else:
                self.Q = Q.to(device=L.device, dtype=L.dtype)
                if self.reduction == "host64":
                    self._Q64 = Q
            self.g = (shift / (lam + shift)).to(device=L.device, dtype=L.dtype)
            return
        W = torch.linalg.solve_triangular(C, L64.T, upper=False).T
        self.W = W if apply == "host64" else W.to(device=L.device, dtype=L.dtype)

    def __call__(self, V: torch.Tensor) -> torch.Tensor:
        if self.apply == "host64":
            V64 = V.detach().to(device=_HOST, dtype=torch.float64)
            out = (V64 - self.W @ (self.W.T @ V64)) / self.shift
            return out.to(device=V.device, dtype=V.dtype)
        if self.apply == "projected":
            return self._apply_projected(V)
        W = self.W if V.dtype == self.W.dtype else self.W.to(V.dtype)
        return (V - W @ (W.T @ V)) / self.shift

    def _apply_projected(self, V: torch.Tensor) -> torch.Tensor:
        vec = V.dim() == 1
        Vm = V.unsqueeze(-1) if vec else V
        Q, g, Qpad = self.Q, self.g, self._Qpad
        if Q.dtype != Vm.dtype:
            Q, g = Q.to(Vm.dtype), g.to(Vm.dtype)
            Qpad = None if Qpad is None else Qpad.to(Vm.dtype)
        red = self.reduction
        c1 = _tmatmul(Q, Vm, red, Qpad=Qpad, Q64=self._Q64)
        Y = Vm - Q @ c1  # (I − Q Qᵀ) V, first pass
        c2 = _tmatmul(Q, Y, red, Qpad=Qpad, Q64=self._Q64)  # what the first pass left along Q
        # z = (Y − Q c2)/s + Q (c1 + c2)/(σ² + s) = (Y − Q (c2 − g ⊙ (c1 + c2)))/s
        out = (Y - Q @ (c2 - g[:, None] * (c1 + c2))) / self.shift
        return out.squeeze(-1) if vec else out

    def logdet(self) -> float:
        """log det(L Lᵀ + shift·I), by the matrix determinant lemma (float64)."""
        n, k = self.L.shape
        return (n - k) * math.log(self.shift) + 2.0 * float(
            torch.log(torch.diagonal(self._C)).sum()
        )

    def sample(self, num: int, generator: torch.Generator | None = None) -> torch.Tensor:
        """Draw ``num`` columns from N(0, L Lᵀ + shift·I): L g₁ + √shift · g₂.

        Normal draws use ``generator`` on the host, in float64, then move to
        L's dtype and device. These are the probes for preconditioned SLQ.
        """
        n, k = self.L.shape
        g1 = torch.randn(k, num, generator=generator, dtype=torch.float64)
        g2 = torch.randn(n, num, generator=generator, dtype=torch.float64)
        L64 = self.L.to(device=_HOST, dtype=torch.float64)
        Z = L64 @ g1 + math.sqrt(self.shift) * g2
        return Z.to(device=self.L.device, dtype=self.L.dtype)


def pivoted_lowrank_preconditioner(
    diag_fn: Callable[[], torch.Tensor],
    rows_fn: Callable[[torch.Tensor], torch.Tensor],
    rank: int,
    shift: float,
    *,
    tol: float = 0.0,
    apply: str = "auto",
    reduction: str | None = None,
) -> PivotedLowRankPreconditioner:
    """Preconditioner (L Lᵀ + shift·I)⁻¹ for K + shift·I, L from ``pivoted_cholesky``.

    ``diag_fn`` and ``rows_fn`` describe K without the shift (see
    :func:`pivoted_cholesky`; one row of K is requested per step). For a GP,
    pass the kernel diagonal and rows, and the noise variance as ``shift``.
    Use the result as ``M=`` in ``cg_block``; its ``logdet()`` and
    ``sample()`` serve preconditioned ``slq_logdet``.

    float64: L is built in float64 on the host, but it is only as accurate
    as the rows ``rows_fn`` returns, and the library cannot see inside the
    callable. On Trn2 a device-side gather of float64 (``K[idx]``,
    ``index_select``, ``torch.cat``) rounds to fp32 (relative error about
    3.6e-8), so a ``rows_fn`` that gathers rows from a float64 K resident on
    the ``neuron`` device gives a preconditioner accurate to about 2e-8, not
    about 1e-15. For float64, keep K (or whatever data ``rows_fn`` reads) on
    the host. Plain copies (``.to``, ``.clone()``, ``.contiguous()``, basic
    indexing) are exact.
    """
    L = pivoted_cholesky(diag_fn, rows_fn, rank, tol=tol)
    return PivotedLowRankPreconditioner(L, shift, apply=apply, reduction=reduction)


def lanczos_tridiag_from_cg(
    alpha: torch.Tensor,
    beta: torch.Tensor,
    col_iterations: torch.Tensor | None = None,
) -> list[torch.Tensor]:
    """Per-column Lanczos tridiagonals T_j from CG coefficients.

    With m CG steps on column j (α₀ … α_{m−1}, β₀ … β_{m−2}),
    T[k, k] = 1/α_k + β_{k−1}/α_{k−1} (the second term absent for k = 0) and
    T[k, k+1] = T[k+1, k] = √β_k / α_k. For preconditioned CG, T_j is the
    Lanczos matrix of M^{1/2} A M^{1/2} (M ≈ A⁻¹) started from the whitened
    residual.

    Args:
        alpha, beta: (iters, R) from ``cg_block(..., return_coeffs=True)``.
        col_iterations: (R,) steps per column (default: all ``iters`` rows).

    Returns:
        List of R float64 host tensors, T_j of shape (m_j, m_j).
    """
    a = alpha.to(device=_HOST, dtype=torch.float64)
    b = beta.to(device=_HOST, dtype=torch.float64)
    iters, R = a.shape
    counts = [iters] * R if col_iterations is None else [int(c) for c in col_iterations.tolist()]
    out = []
    for j in range(R):
        m = counts[j]
        aj, bj = a[:m, j], b[:m, j]
        diag = 1.0 / aj
        if m > 1:
            diag[1:] += bj[: m - 1] / aj[: m - 1]
        T = torch.diag(diag)
        if m > 1:
            off = torch.sqrt(bj[: m - 1]) / aj[: m - 1]
            T += torch.diag(off, 1) + torch.diag(off, -1)
        out.append(T)
    return out


@torch.compiler.disable
def slq_logdet(
    A: torch.Tensor | Callable,
    n: int,
    num_probes: int = 32,
    num_iters: int = 50,
    generator: torch.Generator | None = None,
    M: PivotedLowRankPreconditioner | None = None,
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
    tol: float = 1e-10,
    reduction: str | None = None,
) -> tuple[float, dict]:
    """Stochastic Lanczos quadrature estimate of log det(A) for SPD A.

    Runs one ``cg_block`` over all probes (one operator call per iteration
    for the whole probe block), builds T_j from the CG coefficients, and
    averages ‖w_j‖² · e₁ᵀ log(T_j) e₁.

    - ``M=None``: Rademacher probes z (‖z‖² = n), so the estimate is
      (1/p) Σ_j n · e₁ᵀ log(T_j) e₁.
    - ``M`` a ``PivotedLowRankPreconditioner`` (P = L Lᵀ + s I): probes
      b ~ N(0, P) from ``M.sample``, preconditioned CG, and
      log det A = log det P + (1/p) Σ_j (bⱼᵀ P⁻¹ bⱼ) e₁ᵀ log(T_j) e₁.
      A good P leaves only a small, low-variance remainder to estimate.

    The standard error falls as 1/√num_probes; ``info["std_error"]`` gives
    the sample estimate of it.

    Args:
        A: SPD operator, callable on (n, p) blocks or an (n, n) tensor.
        n: Dimension.
        num_probes: p, the number of probe vectors.
        num_iters: Lanczos steps (CG iterations) per probe.
        generator: Host ``torch.Generator`` for the probes.
        M: Optional ``PivotedLowRankPreconditioner`` (needs ``logdet`` and
            ``sample``).
        dtype, device: Probe dtype and device (default fp32, A's device if A
            is a tensor, else host).
        tol: ``cg_block`` tolerance (columns that converge early end their
            quadrature there).
        reduction: ``cg_block``'s reduction mode (default ``"pairwise"``).

    Returns:
        estimate (float) and info with ``"std_error"``, ``"quadratures"``
        (float64 tensor (p,), per-probe terms, preconditioner logdet not
        included) and ``"cg_info"`` (the ``cg_block`` info).
    """
    if device is None:
        device = A.device if isinstance(A, torch.Tensor) else _HOST
    if M is None:
        Z = torch.randint(0, 2, (n, num_probes), generator=generator, dtype=torch.int64)
        Z = (2 * Z - 1).to(device=device, dtype=dtype)
        base = 0.0
    else:
        if not (hasattr(M, "logdet") and hasattr(M, "sample")):
            raise TypeError("slq_logdet: M must provide logdet() and sample() (see #97)")
        Z = M.sample(num_probes, generator=generator).to(device=device, dtype=dtype)
        base = M.logdet()
    _, info = cg_block(
        A,
        Z,
        M,
        tol=tol,
        maxiter=num_iters,
        check_every=num_iters,
        return_coeffs=True,
        reduction=reduction,
    )
    Ts = lanczos_tridiag_from_cg(info["alpha"], info["beta"], info["col_iterations"])
    w2 = info["rz0"].to(device=_HOST, dtype=torch.float64)
    quads = torch.zeros(num_probes, dtype=torch.float64)
    for j, T in enumerate(Ts):
        if T.shape[0] == 0:
            continue
        theta, U = torch.linalg.eigh(T)
        theta = torch.clamp(theta, min=torch.finfo(torch.float64).tiny)
        quads[j] = w2[j] * (U[0] ** 2 * torch.log(theta)).sum()
    est = base + float(quads.mean())
    std = float(quads.std() / math.sqrt(num_probes)) if num_probes > 1 else float("nan")
    return est, {"std_error": std, "quadratures": quads, "cg_info": info}
