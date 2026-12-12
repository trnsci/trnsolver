"""CPU tests for scripts/bench_complex_embedding.py (#98): the real 2n x 2n
embedding of a self-adjoint H, the post-processing that recovers H's
eigenpairs from those of the embedding, and an end-to-end ``--device cpu`` run.
"""

import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

HERE = os.path.dirname(__file__)
SCRIPT = os.path.join(HERE, "..", "scripts", "bench_complex_embedding.py")
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))

import bench_complex_embedding as bce  # noqa: E402

C128, F64, F32 = torch.complex128, torch.float64, torch.float32


def _args(**kw):
    return SimpleNamespace(**{"seed": 0, "cond": 1e3, "nrhs": 4, **kw})


def _crandn(*shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.complex(
        torch.randn(*shape, generator=g, dtype=F64), torch.randn(*shape, generator=g, dtype=F64)
    )


def test_embedding_is_an_algebra_homomorphism():
    X, Y, B = _crandn(7, 7, seed=1), _crandn(7, 7, seed=2), _crandn(7, 3, seed=3)
    E = bce.embed
    assert torch.allclose(E(X @ Y), E(X) @ E(Y), atol=1e-13)
    assert torch.equal(E(X.mH.resolve_conj()), E(X).T)
    assert torch.equal(bce.unembed(E(X)), X)
    assert torch.equal(bce.unembed_cols(bce.embed_cols(B)), B)
    assert torch.allclose(bce.unembed_cols(E(X) @ bce.embed_cols(B)), X @ B, atol=1e-13)
    assert bce.embed_struct_err(E(X)) == 0.0
    assert bce.embed_struct_err(torch.randn(14, 14, dtype=F64)) > 0.1


@pytest.mark.parametrize("n", [16, 24, 64, 500, 2000])
def test_degenerate_clusters_layout(n):
    lam, clusters, n_occ = bce.eigh_spectrum(n, 1e3, "degen")
    assert [m for _, m in clusters] == [2, 3, 2, 3, 2, 3][: len(clusters)]
    assert len(clusters) == min(6, max(2, n // 8))
    covered = set()
    for p, m in clusters:
        assert p >= 0 and p + m <= n
        assert not (p < n_occ < p + m), "cluster across the occupied boundary"
        assert covered.isdisjoint(range(p, p + m))
        covered.update(range(p, p + m))
        assert torch.all(lam[p : p + m] == lam[p])
        # distinct from both neighbours
        assert p == 0 or lam[p - 1] < lam[p]
        assert p + m == n or lam[p + m] > lam[p]
    assert torch.all(lam[1:] >= lam[:-1])
    assert (lam < 0).sum() == n_occ
    assert lam.abs().max() / lam.abs().min() == pytest.approx(1e3)


def test_pair_groups():
    w = torch.tensor([-1.0, -1.0, 0.5, 0.5 + 3e-4, 2.0, 2.0, 2.0, 2.0])
    # 0.5 and 0.5 + 3e-4 are split by more than the tolerance: merged as a pair
    assert bce.pair_groups(w, 1e-4) == [(0, 2), (2, 4), (4, 8)]
    assert bce.pair_groups(w, 1e-3) == [(0, 2), (2, 4), (4, 8)]
    with pytest.raises(ValueError, match="even number"):
        bce.pair_groups(w[:-1], 1e-4)


@pytest.mark.parametrize("dtype", [F64, F32])
@pytest.mark.parametrize("case,n", [("rand", 24), ("degen", 40), ("degen", 96)])
def test_post_processing_recovers_complex_eigenpairs(case, n, dtype):
    prob = bce.Problem(n, case, _args(), ["eigh"])
    w2, V2 = torch.linalg.eigh(bce.embed(prob.H).to(dtype))
    lam, V, multi = bce.complex_eigh_from_embedding(w2, V2)
    assert lam.dtype == dtype and V.dtype == (C128 if dtype == F64 else torch.complex64)
    assert torch.all(lam[1:] >= lam[:-1])
    assert multi == prob.clusters
    m = bce.eigh_metrics(prob, lam, V)
    tol = 1e-12 if dtype == F64 else 2e-5
    assert m["eig_abs_err_max"] < tol
    assert m["residual"] < tol
    assert m["orth_err"] < (1e-12 if dtype == F64 else 2e-4)
    assert m["vec_sin_max"] < (1e-10 if dtype == F64 else 2e-3)
    if case == "degen":
        assert len(m["cluster_sin"]) == len(prob.clusters)
        assert m["cluster_sin_max"] < (1e-10 if dtype == F64 else 2e-3)
    assert m["proj_err_2"] < (1e-10 if dtype == F64 else 2e-3)


def _pair_columns(u):
    """[x; y] and [-y; x]: the two columns of H~ for the eigenvector u = x + iy."""
    return torch.cat([u.real, u.imag]), torch.cat([-u.imag, u.real])


def test_post_processing_cluster_basis_not_aligned_with_pairs():
    """eigh's basis of a cluster's 2m-dim eigenspace need not follow the pairs.
    Ordered [v1, v2, iv1, iv2], one column per pair gives v1 and iv1 (complex
    dependent); the post-processing still returns an orthonormal basis of the
    cluster."""
    n = 6
    lam = torch.tensor([-1.0, -0.4, 0.3, 0.3, 0.7, 1.0], dtype=F64)
    U = bce.haar_unitary(n, torch.Generator().manual_seed(5))
    cols, w2 = [], []
    for j in range(n):
        if j in (2, 3):
            continue
        cols += _pair_columns(U[:, j])
        w2 += [lam[j], lam[j]]
        if j == 1:  # the cluster (2, 3), in the order [v2, v3, i v2, i v3]
            a, ja = _pair_columns(U[:, 2])
            b, jb = _pair_columns(U[:, 3])
            cols += [a, b, ja, jb]
            w2 += [lam[2]] * 4
    V2 = torch.stack(cols, 1)
    w2 = torch.stack(w2)
    H = bce.hermitian(U, lam)
    assert torch.allclose(bce.embed(H) @ V2, V2 * w2, atol=1e-13)
    # One column per pair inside the cluster: columns 4 and 6 map to v2 and i v2.
    naive = torch.stack([bce.unembed_cols(V2[:, 4:5])[:, 0], bce.unembed_cols(V2[:, 6:7])[:, 0]], 1)
    assert torch.linalg.matrix_rank(naive) == 1
    out, V, multi = bce.complex_eigh_from_embedding(w2, V2)
    assert multi == [(2, 2)]
    assert torch.allclose(out, lam, atol=1e-15)
    assert torch.allclose(V.mH @ V, torch.eye(n, dtype=C128), atol=1e-13)
    assert torch.allclose(H @ V, V * lam.to(C128), atol=1e-13)
    assert bce._sin_max(U[:, 2:4], V[:, 2:4]) < 1e-13


def test_run_records_an_error_and_continues(tmp_path, monkeypatch):
    import trnsolver

    def boom(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr(trnsolver, "eigh", boom)
    out = tmp_path / "e.json"
    argv = ["--n", "8", "--ops", "eigh", "--routes", "native64", "embed32"]
    argv += ["--cases", "rand", "--reps", "1", "--json", str(out)]
    assert bce.main(argv) == 0
    rows = json.loads(out.read_text())["rows"]
    assert [r["route"] for r in rows] == ["native64", "embed32"]
    for r in rows:
        assert r["api"]["error"] == "RuntimeError: boom"
        assert r["api"]["stage"] == "core" and r["api"]["call"] == "first"
        assert r["torch"]["accuracy"]["eig_abs_err_max"] < 1e-5


def test_cli_end_to_end_cpu(tmp_path):
    out = tmp_path / "bench.json"
    # -P (no script directory on sys.path), as on the device, is Python 3.11+.
    safe_path = ["-P"] if sys.version_info >= (3, 11) else []
    proc = subprocess.run(
        [sys.executable, *safe_path, SCRIPT, "--device", "cpu", "--n", "12", "20", "--reps", "1"]
        + ["--json", str(out)],
        capture_output=True,
        text=True,
        check=True,
        cwd=tmp_path,
    )
    lines = [json.loads(s[7:]) for s in proc.stdout.splitlines() if s.startswith("RESULT ")]
    # per n: eigh x {rand, degen} and solve_spd, inv_sqrt_spd x {rand}, each x 4 routes
    assert len(lines) == 2 * 4 * 4
    doc = json.loads(out.read_text())
    assert doc["rows"] == lines and doc["skipped"] == []
    assert doc["meta"]["device"] == "cpu"
    for r in lines:
        assert "accuracy" in r["api"], r["api"]
        a = r["api"]["accuracy"]
        assert r["api"]["t_warm_median_s"] >= 0 and r["api"]["t_first_s"] >= 0
        if r["route"] == "embed_fp64":
            assert r["torch"] == {"skipped": "no raw torch op for this route"}
        else:
            assert "accuracy" in r["torch"]
        hi = r["route"] in ("native128", "embed_fp64")
        tol = 1e-10 if hi else 1e-3
        if r["op"] == "eigh":
            assert a["proj_err_2"] < tol
            if r["route"] != "embed_fp64":
                assert a["eig_abs_err_max"] < tol and a["residual"] < tol
                if r["case"] == "degen":
                    assert a["cluster_sin_max"] < (1e-10 if hi else 1e-2)
            else:
                assert a["iters_to_conv"] is not None
        else:
            assert a["rel_error"] < tol
        if r["route"].startswith("embed"):
            assert r["n_embedded"] == 2 * r["n"]
            assert set(r["api"]["warm_stages_median_s"]) == {"embed", "core", "post"}
    assert "| eigh | embed32 | 20 | degen | api |" in proc.stdout
