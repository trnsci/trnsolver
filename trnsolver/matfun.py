"""GEMM-only matrix functions for SCF and DFT (#149).

Two matrix functions that need no eigenvectors, built only from matrix
products and O(n^2) elementwise work:

- :func:`trnsolver.inv_sqrt_spd_ns` (in ``factor.py``): S^{-1/2} by the
  coupled Newton–Schulz iteration, optionally with minimax first-iteration
  polynomials; the schedule helpers are here.
- :func:`density_purification`: the SCF density matrix from the Fock matrix by
  canonical (Palser–Manolopoulos) or SP2 (Niklasson) purification.

Both run a fixed number of iterations on fixed shapes, with no host
synchronisation inside the loop: the branch each purification step takes is
a ``torch.where`` on a scalar tensor, not Python control flow. A fixed
iteration count compiles into one static Tensor Engine schedule
(trnsci/trnsci#176, rule 4). The ``precision=`` hook (``_precision.py``)
routes each product, so precision can be staged per iteration
(trnsci/trnsci#172), for example fp32 products for the early iterations and
``trnblas.gemm_fp64`` for the late ones, as in the large-scale DFT
purification on TPUs (Pederson et al., arXiv 2202.01255).

References:

- Newton–Schulz for the matrix square root and its inverse (coupled form):
  N. J. Higham, *Functions of Matrices: Theory and Computation*, SIAM 2008,
  chapter 6.
- Minimax ("Polar Express") polynomials: N. Amsel, D. Persson, C. Musco and
  R. M. Gower, "The Polar Express: optimal matrix sign methods and their
  application to the Muon algorithm", arXiv 2505.16932 (2025). The step
  polynomial is the odd degree-3 minimax approximation to 1 on the current
  singular-value interval; the greedy composition is their construction.
- Canonical purification: A. H. R. Palser and D. E. Manolopoulos,
  "Canonical purification of the density matrix in electronic-structure
  theory", Phys. Rev. B 58, 12704 (1998).
- SP2: A. M. N. Niklasson, "Expansion algorithm for the density matrix",
  Phys. Rev. B 66, 155115 (2002).
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import torch

from . import _precision
from .nki.dispatch import _fp64_host_guard

__all__ = [
    "PurificationResult",
    "density_purification",
    "ns_coefficients",
    "ns_iteration_count",
]


# ----------------------------------------------------------------------
# Newton–Schulz schedule
# ----------------------------------------------------------------------
#
# The coupled iteration Y_{k+1} = Y_k T_k, Z_{k+1} = T_k Z_k with
# T_k = c1 I + c3 Z_k Y_k keeps Y_k and Z_k polynomials in A. On an
# eigenvalue x = lambda / s of the scaled A, with sigma = sqrt(x), one step
# maps sigma to g(sigma) = c1 sigma + c3 sigma^3 (the odd cubic of the polar
# Newton–Schulz family), and Z_k converges to (A / s)^{-1/2} as sigma -> 1.
# Newton–Schulz is (c1, c3) = (3/2, -1/2). The minimax step is the odd cubic
# with the smallest max |1 - g| on the current interval [a, b] of sigma; it
# equioscillates at a, at its maximum sigma*, and at b, which gives it in
# closed form. Its image is [1 - E, 1 + E], the next step's interval.


def _minimax_cubic(a: float, b: float) -> tuple[float, float, float]:
    """(c1, c3, E): the odd cubic c1 s + c3 s^3 closest to 1 on [a, b] in max
    norm, and its error E. Equioscillation at a, s*, b with g(a) = g(b) =
    1 - E and g(s*) = 1 + E, s*^2 = (a^2 + ab + b^2) / 3."""
    q = a * a + a * b + b * b
    s_star = math.sqrt(q / 3.0)
    c3 = -2.0 / (2.0 * s_star**3 + a * b * (a + b))
    c1 = -c3 * q
    err = 1.0 - (c1 * a + c3 * a**3)
    return c1, c3, err


def _cubic_image(c1: float, c3: float, a: float, b: float) -> tuple[float, float]:
    """The image [lo, hi] of [a, b] under s -> c1 s + c3 s^3 (0 < a <= b)."""

    def g(s):
        return c1 * s + c3 * s**3

    vals = [g(a), g(b)]
    if c3 < 0:
        sc = math.sqrt(-c1 / (3.0 * c3))
        if a < sc < b:
            vals.append(g(sc))
    return min(vals), max(vals)


def ns_coefficients(
    iters: int, polynomial: str = "newton", cond: float | None = None
) -> list[tuple[float, float]]:
    """Per-iteration ``(c1, c3)`` for ``T_k = c1 I + c3 Z_k Y_k``.

    ``polynomial="newton"``: Newton–Schulz, ``(1.5, -0.5)`` every iteration.
    ``polynomial="minimax"``: the greedy minimax cubic schedule of arXiv
    2505.16932 for eigenvalues of the scaled matrix in ``[1 / cond, 1]``.
    Its coefficients tend to Newton–Schulz as the interval closes on 1.
    Eigenvalues below ``1 / cond`` still converge, only more slowly, so
    ``cond`` may be a rough upper bound on ``s / lambda_min`` (``s`` the
    scaling; see :func:`trnsolver.inv_sqrt_spd_ns`).
    """
    if iters < 0:
        raise ValueError(f"iters must be >= 0; got {iters}")
    if polynomial == "newton":
        return [(1.5, -0.5)] * iters
    if polynomial != "minimax":
        raise ValueError(f"polynomial must be 'newton' or 'minimax'; got {polynomial!r}")
    if cond is None or not cond >= 1.0:
        raise ValueError(f"polynomial='minimax' needs cond >= 1; got {cond!r}")
    a, b = cond**-0.5, 1.0
    out = []
    for _ in range(iters):
        c1, c3, _err = _minimax_cubic(a, b)
        out.append((c1, c3))
        a, b = _cubic_image(c1, c3, a, b)
    return out


def ns_iteration_count(
    cond: float, tol: float, polynomial: str = "minimax", max_iters: int = 200
) -> int:
    """Iterations the schedule needs, in exact arithmetic, to bring every
    eigenvalue of ``Z_k Y_k`` in ``[1 / cond, 1]`` within ``tol`` of 1.

    Data-independent: it depends only on ``cond``, ``tol`` and the
    polynomial, so it fixes the iteration count (and the compiled schedule)
    ahead of time. Rounding sets a floor of a few ulps times n on what the
    iteration reaches.
    """
    a, b = cond**-0.5, 1.0
    for k in range(max_iters + 1):
        if max(1.0 - a * a, b * b - 1.0) <= tol:
            return k
        if polynomial == "minimax":
            c1, c3, _ = _minimax_cubic(a, b)
        elif polynomial == "newton":
            c1, c3 = 1.5, -0.5
        else:
            raise ValueError(f"polynomial must be 'newton' or 'minimax'; got {polynomial!r}")
        a, b = _cubic_image(c1, c3, a, b)
    raise ValueError(f"no convergence to tol={tol:g} within {max_iters} iterations (cond={cond:g})")


def _ns_scale(A: torch.Tensor, scaling) -> torch.Tensor:
    """s >= lambda_max(A) from a cheap norm bound (a 0-d tensor, no host sync)."""
    if isinstance(scaling, (int, float)) and not isinstance(scaling, bool):
        if not scaling > 0:
            raise ValueError(f"scaling must be positive; got {scaling}")
        return torch.as_tensor(float(scaling), dtype=A.dtype, device=A.device)
    if scaling == "fro":
        return torch.linalg.norm(A, ord="fro")
    inf = A.abs().sum(-1).amax()  # max row sum: Gershgorin bound on |lambda|
    if scaling == "inf":
        return inf
    if scaling == "bound":
        return torch.minimum(torch.linalg.norm(A, ord="fro"), inf)
    raise ValueError(f"scaling must be 'bound', 'fro', 'inf' or a positive number; got {scaling!r}")


def _ns_step(Y, Z, c1: float, c3: float, gemm, first: bool):
    """One coupled step. On the first step Z = I, so Z Y = Y and T Z = T."""
    n = Y.shape[-1]
    eye = torch.eye(n, dtype=Y.dtype, device=Y.device)
    M = Y if first else gemm(Z, Y)
    T = c1 * eye + c3 * M
    return gemm(Y, T), (T if first else gemm(T, Z))


def _ns_fixed(A: torch.Tensor, coeffs, s: torch.Tensor, gemm_k, gemm_last, residual=True):
    """Fixed-iteration coupled NS. Returns (A^{-1/2}, ||Y Z - I||_F / sqrt(n)),
    both tensors (the residual None with ``residual=False``, which saves its
    product); no host synchronisation."""
    n = A.shape[-1]
    eye = torch.eye(n, dtype=A.dtype, device=A.device)
    Y, Z = A / s, eye
    for k, (c1, c3) in enumerate(coeffs):
        Y, Z = _ns_step(Y, Z, c1, c3, gemm_k(k), first=(k == 0))
    res = None
    if residual:
        res = torch.linalg.norm(gemm_last(Y, Z) - eye, ord="fro") / math.sqrt(n)
    X = 0.5 * (Z + Z.mT) / torch.sqrt(s)
    return X, res


# ----------------------------------------------------------------------
# Density-matrix purification
# ----------------------------------------------------------------------


@dataclass
class PurificationResult:
    """Result of :func:`density_purification`.

    Attributes:
        P: density projector in the input (AO) basis, ``X P_orth X^T``. With
            S, ``P S P = P`` and ``tr(P S) = n_occ`` at convergence. It is the
            projector on the occupied space, ``C_occ C_occ^T``; the
            closed-shell density is ``2 P``.
        P_orth: the purified projector in the orthonormal basis (m, m).
        X: the orthonormalising transform used (``S^{-1/2}`` when computed
            here), or None without S and X, in the dtype and on the device the
            transforms used: F's for ``"device"`` and ``"native"``, float64 on
            the host for ``"host64"``. Pass it back as ``X=`` on later SCF
            iterations of the same geometry to skip S^{-1/2} and any copy.
        energy: ``tr(P F)``, the sum of the occupied orbital energies at
            convergence (closed shell: ``2 tr(P F)``), accumulated in float64.
        idempotency_error: ``||P_orth^2 - P_orth||_F`` after the last iteration.
        trace_error: ``|tr(P_orth) - n_occ|``.
        iters: purification iterations run (fixed).
        method: ``"canonical"`` or ``"sp2"``.
        history: ``tr(P_orth - P_orth^2)`` at the start of each iteration
            (iters,): the convergence trace, free of extra products. It tends
            to 0 for a gapped spectrum.
        ns_iters: Newton–Schulz iterations for ``S^{-1/2}`` (0 if not computed).
        ns_residual: ``||Y Z - I||_F / sqrt(n)`` of that iteration, or None.
            With ``transforms="device"`` it is ``||X^T S X - I||_F / sqrt(m)``
            of the refined host float64 X, before X is rounded to F's dtype.
        x_refinements: host float64 orthonormality corrections applied to the
            device Newton–Schulz X (``transforms="device"``; 0 otherwise, and
            -1 if the device X was too far off and X came from host float64
            Newton–Schulz instead).
    """

    P: torch.Tensor
    P_orth: torch.Tensor
    X: torch.Tensor | None
    energy: float
    idempotency_error: float
    trace_error: float
    iters: int
    method: str
    history: torch.Tensor
    ns_iters: int = 0
    ns_residual: float | None = None
    x_refinements: int = 0


_DEFAULT_ITERS = {"canonical": 80, "sp2": 80}
_TRANSFORMS = ("auto", "device", "native", "host64")


def _resolve_transforms(transforms: str, F: torch.Tensor, has_basis: bool) -> str:
    """``"auto"`` → ``"device"`` for float32 F on a device (not the CPU) with
    S or X given, else ``"native"`` (CPU and float64 unchanged).

    Trn2, window 9 (PR #154), sp2 at n = 2048 / 3508: the purification loop
    alone was 29-54x faster than host fp64 ``eigh``, but with the four host
    fp64 transforms of ``"host64"`` per call only 2.8x (3.9 of 4.2 s at 3508
    in the host products). ``"device"`` keeps the transforms on the device
    and moves only the accuracy-critical part, the orthonormality of X, to
    the host, once per geometry. Window 8's ``"native"`` energy error (2.9e-3
    to 3.2e-3 Ha) is its fp32 Newton–Schulz X (on the CPU that X with
    float64 transforms is as far off), which ``"device"`` corrects.
    """
    if transforms not in _TRANSFORMS:
        raise ValueError(f"transforms must be one of {_TRANSFORMS}; got {transforms!r}")
    if transforms != "auto":
        return transforms
    if has_basis and F.dtype == torch.float32 and F.device.type != "cpu":
        return "device"
    return "native"


def _trace_product(P: torch.Tensor, Fo: torch.Tensor) -> float:
    """``tr(P Fo)`` for symmetric P and Fo, i.e. ``sum(P * Fo)``, accumulated
    in float64. Below float64 the row sums run in the iterate's dtype on its
    device (n values come back), so the energy is not rounded to the dtype's
    spacing at |E| (fp32: 6e-5 at |E| = 600, 1.2e-4 at 1200)."""
    if P.dtype == torch.float64:
        return float((P * Fo).sum())
    return float((P * Fo).sum(-1).to("cpu", torch.float64).sum())


_REFINE_START_MAX = 0.1  # ||X^T S X - I||_F / sqrt(m) at or above this: no correction
_REFINE_STEPS = 3  # quadratic: 0.1 -> 8e-3 -> 5e-5 -> 2e-9
_REFINE_TOL_EPS = 4.0  # stop at 4 eps(F's dtype): X rounded to fp32 sits at ~3 eps
_REFINE_TOL_MIN = 1e-12  # float64 F: Newton–Schulz already sits at its rounding floor


def _orth_refine64(X: torch.Tensor, S64: torch.Tensor, tol: float):
    """Correct the orthonormality of X (host float64) against S64.

    With ``X^T S X = I + R``, ``X (I - R / 2)`` has residual exactly
    ``-3/4 R^2 + 1/4 R^3`` (any X with ``X^T S X = I`` serves, so X need not
    stay symmetric). One correction takes an fp32 Newton–Schulz X (residual
    2e-5 to 3e-4 at kappa(S) = 1e4, n = 1024 to 3508) to 1e-9 to 3e-7, below
    the ~4e-7 that rounding X to fp32 adds back. Each step is the residual (2
    products) and the correction (1); a typical call is 5 host products.
    Returns ``(X, residual, steps)``; ``steps = -1`` when the start is too far
    off to correct, so the caller falls back to host Newton–Schulz.
    """
    m = X.shape[-1]
    eye = torch.eye(m, dtype=X.dtype)
    for step in range(_REFINE_STEPS + 1):
        R = _sym(X.mT @ (S64 @ X)) - eye
        res = float(torch.linalg.norm(R) / math.sqrt(m))
        if not res < _REFINE_START_MAX:  # also nan / inf
            return X, res, -1
        if res <= tol or step == _REFINE_STEPS:
            return X, res, step
        X = X - 0.5 * (X @ R)
    raise AssertionError("unreachable")


def _ns64_host(S64, ns_iters, ns_cond, ns_polynomial):
    """X = S^{-1/2} by fixed Newton–Schulz in host float64:
    ``(X, iters, ||Y Z - I||_F / sqrt(n))``."""
    if ns_iters is None:
        ns_iters = ns_iteration_count(ns_cond, 50.0 * torch.finfo(torch.float64).eps, ns_polynomial)
    coeffs = ns_coefficients(ns_iters, ns_polynomial, ns_cond)
    X64, res = _ns_fixed(S64, coeffs, _ns_scale(S64, "bound"), lambda k: torch.matmul, torch.matmul)
    return X64, ns_iters, float(res)


def _x_device(S, F, gemm_last, ns_iters, ns_cond, ns_polynomial):
    """``transforms="device"``: X = S^{-1/2} by fixed Newton–Schulz in F's
    dtype on F's device, then its orthonormality corrected against S in host
    float64 (:func:`_orth_refine64`), then X back in F's dtype on F's device.

    The device does the Newton–Schulz products (3 per iteration); the host
    does about 5 float64 n^3 products instead of the ~33 of host Newton–Schulz
    (window 9 at n = 3508: 34 s for the host-NS first call on 2 vCPUs).
    Returns ``(X, ns_iters, residual, refinements)``.
    """
    host, f64 = torch.device("cpu"), torch.float64
    S_dev = S.to(F.device, F.dtype)
    if ns_iters is None:
        ns_iters = ns_iteration_count(ns_cond, 50.0 * torch.finfo(F.dtype).eps, ns_polynomial)
    coeffs = ns_coefficients(ns_iters, ns_polynomial, ns_cond)
    X0, _ = _ns_fixed(
        S_dev, coeffs, _ns_scale(S_dev, "bound"), lambda k: gemm_last, gemm_last, residual=False
    )
    S64 = S.to(host, f64)
    tol = max(_REFINE_TOL_EPS * torch.finfo(F.dtype).eps, _REFINE_TOL_MIN)
    X64, res, steps = _orth_refine64(X0.to(host, f64), S64, tol)
    if steps < 0:
        warnings.warn(
            f"density_purification: the device Newton–Schulz X is too far from "
            f"orthonormal to correct (||X^T S X - I||_F / sqrt(m) = {res:.1e}); "
            f"computing X by host float64 Newton–Schulz instead. Raise ns_cond, "
            f"or pass X= (e.g. trnsolver.orthogonalizer(S).X).",
            RuntimeWarning,
            stacklevel=4,  # _x_device, density_purification, the host guard, caller
        )
        X64, ns_iters, res = _ns64_host(S64, None, ns_cond, ns_polynomial)
    return X64.to(F.device, F.dtype), ns_iters, res, steps


def _gershgorin(F: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    d = torch.diagonal(F)
    r = F.abs().sum(-1) - d.abs()
    return (d - r).amin(), (d + r).amax()


def _sym(P: torch.Tensor) -> torch.Tensor:
    return 0.5 * (P + P.mT)


def _canonical(Fo, n_occ, iters, gemm_k, emin, emax):
    """Palser–Manolopoulos canonical purification (PRB 58, 12704, 1998).

    Trace-conserving: P_0 has trace n_occ, and each step keeps it. The step
    coefficient c_k = tr(P^2 - P^3) / tr(P - P^2) picks one of two cubics;
    the pick is a torch.where on 0-d tensors (no host branch).
    """
    m = Fo.shape[-1]
    eye = torch.eye(m, dtype=Fo.dtype, device=Fo.device)
    mu = torch.diagonal(Fo).sum() / m
    tiny = torch.finfo(Fo.dtype).tiny
    lam = torch.minimum(
        n_occ / torch.clamp(emax - mu, min=tiny), (m - n_occ) / torch.clamp(mu - emin, min=tiny)
    )
    P = (lam / m) * (mu * eye - Fo) + (n_occ / m) * eye
    eps = torch.finfo(Fo.dtype).eps
    hist = []
    for k in range(iters):
        g = gemm_k(k)
        P2 = g(P, P)
        P3 = g(P2, P)
        t1 = torch.diagonal(P).sum() - torch.diagonal(P2).sum()  # tr(P - P^2)
        t2 = torch.diagonal(P2).sum() - torch.diagonal(P3).sum()  # tr(P^2 - P^3)
        hist.append(t1)
        ok = t1 > eps * m
        c = torch.where(
            ok, t2 / torch.where(ok, t1, torch.ones_like(t1)), 0.5 * torch.ones_like(t1)
        )
        c = torch.clamp(c, 0.0, 1.0)
        low = c <= 0.5
        # c <= 1/2: [(1 - 2c) P + (1 + c) P^2 - P^3] / (1 - c)
        # c >  1/2: [(1 + c) P^2 - P^3] / c
        den = torch.where(low, 1.0 - c, c)
        a1 = torch.where(low, 1.0 - 2.0 * c, torch.zeros_like(c)) / den
        a2 = (1.0 + c) / den
        a3 = -1.0 / den
        P = _sym(a1 * P + a2 * P2 + a3 * P3)
    return P, hist


def _sp2(Fo, n_occ, iters, gemm_k, emin, emax):
    """Niklasson's trace-correcting SP2 purification (PRB 66, 155115, 2002).

    Each step is P^2 or 2P - P^2, whichever trace is closer to n_occ; tr(P^2)
    = ||P||_F^2 for symmetric P, so the choice needs no extra product. The
    choice is a torch.where on 0-d tensors (no host branch).

    The last two of ``iters`` steps take a fixed branch, 2P - P^2 and then
    P^2 (#164). Past convergence, rounding decides the trace test, and a run
    of the same branch doubles the error on one side of the spectrum at every
    step. So ``||P^2 - P||_F`` does not settle at its rounding floor. It
    jumps by up to two orders of magnitude at iterations that depend on the
    GEMM's rounding. CPU fp32, n = 1024, gapped: 1.0e-3 at iteration 92 of
    120 with Accelerate's sgemm, and 1.9e-3 at 114 with 16-wide fp32
    k-blocks, against a floor of 1e-6 to 1e-5. The fixed pair squares the
    error at both ends of the spectrum, e -> (2e - e^2)^2 ~ 4e^2 near 0 and
    e -> 2e^2 - e^4 near 1. A converged loop therefore ends at the floor,
    whatever iteration it stops at. Same product count, no host branch.
    With ``iters = 1`` the one step is P^2.
    """
    m = Fo.shape[-1]
    eye = torch.eye(m, dtype=Fo.dtype, device=Fo.device)
    P = (emax * eye - Fo) / (emax - emin)
    hist = []
    for k in range(iters):
        P2 = gemm_k(k)(P, P)
        tr = torch.diagonal(P).sum()
        tr2 = torch.diagonal(P2).sum()
        hist.append(tr - tr2)
        if k == iters - 2:
            P = _sym(2.0 * P - P2)
        elif k == iters - 1:
            P = _sym(P2)
        else:
            square = (tr2 - n_occ).abs() < (2.0 * tr - tr2 - n_occ).abs()
            P = _sym(torch.where(square, P2, 2.0 * P - P2))
    return P, hist


def _purify_fixed(Fo, n_occ, method, iters, gemm_k, gemm_last, bounds=None):
    """Purification in the orthonormal basis. Returns tensors only (no host
    sync): (P, history, ||P^2 - P||_F, |tr P - n_occ|)."""
    if bounds is None:
        emin, emax = _gershgorin(Fo)
    else:
        emin = torch.as_tensor(float(bounds[0]), dtype=Fo.dtype, device=Fo.device)
        emax = torch.as_tensor(float(bounds[1]), dtype=Fo.dtype, device=Fo.device)
    if method == "canonical":
        P, hist = _canonical(Fo, n_occ, iters, gemm_k, emin, emax)
    elif method == "sp2":
        P, hist = _sp2(Fo, n_occ, iters, gemm_k, emin, emax)
    else:
        raise ValueError(f"method must be 'canonical' or 'sp2'; got {method!r}")
    idem = torch.linalg.norm(gemm_last(P, P) - P, ord="fro")
    trace = (torch.diagonal(P).sum() - n_occ).abs()
    history = torch.stack(hist) if hist else Fo.new_zeros(0)
    return P, history, idem, trace


@_fp64_host_guard("density_purification")
def density_purification(
    F: torch.Tensor,
    S: torch.Tensor | None = None,
    *,
    n_occ: int,
    X: torch.Tensor | None = None,
    method: str = "canonical",
    iters: int | None = None,
    precision=None,
    bounds: tuple[float, float] | None = None,
    ns_iters: int | None = None,
    ns_cond: float = 1e6,
    ns_polynomial: str = "minimax",
    transforms: str = "auto",
) -> PurificationResult:
    """SCF density matrix from the Fock matrix, without eigenvectors.

    Matrix products only, a fixed number of iterations, fixed shapes (#149).
    The orthonormal-basis Fock matrix is ``F' = X^T F X``; purification maps
    it to the projector ``P'`` on its ``n_occ`` lowest eigenvectors, and the
    AO density projector is ``P = X P' X^T``.

    Args:
        F: symmetric Fock matrix (n, n), real.
        S: overlap matrix (n, n). If given without ``X``, ``X = S^{-1/2}``
            (Löwdin) by :func:`trnsolver.inv_sqrt_spd_ns` with a fixed
            iteration count (see ``transforms`` for where). Omit S and X for
            an orthonormal basis.
        n_occ: number of occupied orbitals (closed shell: electrons / 2).
        X: an orthonormalising transform (n, m) with ``X^T S X = I``, e.g.
            ``trnsolver.orthogonalizer(S).X`` (which may drop near-dependent
            directions, m < n). Takes precedence over S.
        method: ``"canonical"`` (Palser–Manolopoulos 1998; 2 products per
            iteration, trace-conserving) or ``"sp2"`` (Niklasson 2002; 1
            product per iteration, trace-correcting).
        iters: fixed purification iteration count (default 80). Both
            methods converge quadratically once eigenvalues have separated;
            the count before that grows like log(spectral width / gap).
        precision: GEMM routing per iteration (see ``trnsolver._precision``):
            None (``torch.matmul``), ``"fp32"``, ``"fp64"`` / ``"ozaki1"`` /
            ``"ozaki2"`` (``trnblas.gemm_fp64``), a dict of ``gemm_fp64``
            keywords, a callable, or a list of these per iteration. The basis
            transforms, S^{-1/2} and the final check use the last entry.
        bounds: ``(e_min, e_max)`` bounds on the spectrum of ``F'``. Default:
            Gershgorin discs of ``F'``.
        ns_iters: Newton–Schulz iterations for ``S^{-1/2}``. Default:
            :func:`ns_iteration_count` for ``ns_cond`` at the dtype's precision.
        ns_cond: assumed bound on ``s / lambda_min(S)`` for the S^{-1/2}
            schedule (``s`` the norm-bound scaling).
        ns_polynomial: ``"minimax"`` (default) or ``"newton"``.
        transforms: where ``X``, ``F' = X^T F X`` and ``P = X P' X^T`` are
            computed.

            - ``"device"``: in F's dtype on F's device, through
              ``precision``'s last entry, like ``"native"``. Only the
              orthonormality of X goes to the host: when X is computed here,
              the fixed Newton–Schulz runs on F's device and its
              ``X^T S X - I`` is then corrected in host float64 against S as
              given (about 5 n^3 host products, once per geometry; pass S in
              float64 to keep its precision). ``result.X`` is that X in F's
              dtype on F's device: pass it back as ``X=`` on later SCF
              iterations and nothing runs on the host.
            - ``"native"``: everything in F's dtype on F's device, including
              the Newton–Schulz X.
            - ``"host64"``: in float64 on the host, from S / X / F as given.
              Only the purification loop and its idempotency check run in F's
              dtype on F's device, and ``result.X`` is the float64 host X.
              ``precision=`` routes only the loop. Four host float64 n^3
              products per call.
            - ``"auto"`` (default): ``"device"`` for float32 F on a device
              with S or X given, else ``"native"`` (CPU and float64 runs are
              unchanged).

            Trn2, window 9 (sp2, n = 2048 / 3508, one logical core, host
            ``eigh`` on 2 vCPUs): the fp32 loop alone ran 29-54x faster
            than host fp64 ``eigh``, ``"host64"`` end to end only 2.8x (its
            host products took 3.9 of 4.2 s at 3508) and its first call,
            with host Newton–Schulz, was slower than ``eigh``. ``"native"``
            lost about 3 digits of energy (2.9e-3 to 3.2e-3 Ha), almost all
            from its fp32 Newton–Schulz X (CPU: the same X with float64
            transforms is as far off), which ``"device"`` corrects. CPU fp32
            at n = 1024-3508 (a pessimistic stand-in for the device's fp32
            products; ``docs/api/eigen.md``): energy error 1.6e-5 to 5.5e-4
            Ha for ``"device"``, 1.2e-5 to 2.7e-4 for ``"host64"``, 6.8e-3
            to 0.14 for ``"native"``; density error within 1.2-4.2x of
            ``"host64"``'s.

    Returns:
        :class:`PurificationResult` with the density, the convergence report
        (idempotency and trace errors, per-iteration ``tr(P' - P'^2)``) and
        the iteration counts.

    In an SCF, X depends only on the geometry: pass S on the first
    iteration and ``X=result.X`` on every later one (or build X once with
    ``trnsolver.orthogonalizer(S).X``)::

        r = density_purification(F, S64, n_occ=n_occ, method="sp2")
        X = r.X  # on F's device, in F's dtype
        while not converged:
            F = fock(r.P)
            r = density_purification(F, X=X, n_occ=n_occ, method="sp2")

    Compiling: the loop (``matfun._purify_fixed``) traces to one graph with
    ``torch.compile(fullgraph=True)``. On Trn2 (window 8, sp2, gapped) that
    paid only at n ≤ 1024: 0.041 s compiled against 0.062–0.068 s eager at
    1024 (0.0165 s compiled at 512), but 0.121 against 0.091 s at 2048 and
    parity at 3508, where the cold compile also ran past 19 minutes. Run it
    eagerly (as this function does) above n ≈ 1024.
    """
    if F.is_complex():
        raise NotImplementedError("density_purification: complex F is not supported")
    if F.ndim != 2 or F.shape[0] != F.shape[1]:
        raise ValueError(f"F must be (n, n); got {tuple(F.shape)}")
    if iters is None:
        if method not in _DEFAULT_ITERS:
            raise ValueError(f"method must be 'canonical' or 'sp2'; got {method!r}")
        iters = _DEFAULT_ITERS[method]
    gemm_k, gemm_last = _precision.schedule(precision)
    transforms = _resolve_transforms(transforms, F, X is not None or S is not None)
    if transforms == "host64" and (X is not None or S is not None):
        return _purify_host64(
            F,
            S,
            X,
            n_occ,
            method,
            iters,
            gemm_k,
            gemm_last,
            bounds,
            ns_iters,
            ns_cond,
            ns_polynomial,
        )

    ns_res = None
    n_ns = 0
    n_refine = 0
    if X is None and S is not None:
        if S.shape != F.shape:
            raise ValueError(f"S must match F's shape {tuple(F.shape)}; got {tuple(S.shape)}")
        if transforms == "device":
            X, n_ns, ns_res, n_refine = _x_device(S, F, gemm_last, ns_iters, ns_cond, ns_polynomial)
        else:
            S = S.to(F.device, F.dtype)
            if ns_iters is None:
                tol = 50.0 * torch.finfo(F.dtype).eps
                ns_iters = ns_iteration_count(ns_cond, tol, ns_polynomial)
            n_ns = ns_iters
            coeffs = ns_coefficients(ns_iters, ns_polynomial, ns_cond)
            X, ns_res = _ns_fixed(S, coeffs, _ns_scale(S, "bound"), lambda k: gemm_last, gemm_last)
    if X is not None:
        X = X.to(F.device, F.dtype)
        m = X.shape[-1]
        Fo = _sym(gemm_last(gemm_last(X.mT, F), X))
    else:
        m = F.shape[-1]
        Fo = _sym(F)
    if not 0 <= n_occ <= m:
        raise ValueError(f"n_occ must be in [0, {m}]; got {n_occ}")

    P, history, idem, trace = _purify_fixed(Fo, n_occ, method, iters, gemm_k, gemm_last, bounds)
    P_ao = _sym(gemm_last(gemm_last(X, P), X.mT)) if X is not None else P
    return PurificationResult(
        P=P_ao,
        P_orth=P,
        X=X,
        energy=_trace_product(P, Fo),  # tr(P' F') = tr(P F)
        idempotency_error=float(idem),
        trace_error=float(trace),
        iters=iters,
        method=method,
        history=history,
        ns_iters=n_ns,
        ns_residual=None if ns_res is None else float(ns_res),
        x_refinements=n_refine,
    )


def _purify_host64(
    F, S, X, n_occ, method, iters, gemm_k, gemm_last, bounds, ns_iters, ns_cond, ns_polynomial
):
    """``transforms="host64"``: X, F' and P = X P' X^T in host float64; the
    loop in F's dtype on F's device (the bench's ``fp32orth`` arm)."""
    host, f64 = torch.device("cpu"), torch.float64
    ns_res = None
    n_ns = 0
    if X is None:
        if S.shape != F.shape:
            raise ValueError(f"S must match F's shape {tuple(F.shape)}; got {tuple(S.shape)}")
        X64, n_ns, ns_res = _ns64_host(S.to(host, f64), ns_iters, ns_cond, ns_polynomial)
    else:
        X64 = X.to(host, f64)
    m = X64.shape[-1]
    if not 0 <= n_occ <= m:
        raise ValueError(f"n_occ must be in [0, {m}]; got {n_occ}")
    Fo64 = _sym(X64.mT @ F.to(host, f64) @ X64)
    Fo = Fo64.to(F.device, F.dtype)

    P, history, idem, trace = _purify_fixed(Fo, n_occ, method, iters, gemm_k, gemm_last, bounds)
    P64 = P.to(host, f64)
    P_ao = _sym(X64 @ P64 @ X64.mT).to(F.device, F.dtype)
    energy = (P64 * Fo64).sum()  # tr(P' F') = tr(P F), in float64
    return PurificationResult(
        P=P_ao,
        P_orth=P,
        X=X64,
        energy=float(energy),
        idempotency_error=float(idem),
        trace_error=float(trace),
        iters=iters,
        method=method,
        history=history,
        ns_iters=n_ns,
        ns_residual=ns_res,
    )
