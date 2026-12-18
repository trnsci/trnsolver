"""CPU tests for the host input of scripts/bench_gp_precond.py (#163).

On the trn2 host (AVX-512, torch +cpu with MKL), the first float64 torch.cos
call in a process gave a different y in 8 of 31 fresh processes at 2 threads,
and in 0 of 20 at 1 thread. The bench now builds the input at 1 thread.

Apple-silicon torch has no MKL, so there the cross-process test passes with or
without the fix; x86 Linux wheels (CI) use MKL. The thread test checks the
mechanism on every host: torch.cos runs at 1 thread, and the caller's count
comes back afterwards.
"""

import json
import os
import subprocess
import sys

import pytest
import torch

HERE = os.path.dirname(__file__)
SCRIPTS = os.path.join(HERE, "..", "scripts")
sys.path.insert(0, SCRIPTS)

import bench_gp_precond as bench  # noqa: E402

N = 20000  # two RFF blocks of X, one of X_test


@pytest.fixture
def two_threads():
    prev = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(prev)


def test_synthetic_field_runs_cos_at_one_thread(two_threads, monkeypatch):
    seen = []
    cos = torch.cos

    def spy(x):
        seen.append(torch.get_num_threads())
        return cos(x)

    monkeypatch.setattr(torch, "cos", spy)
    bench.synthetic_field(N, 3, n_test=100)
    assert seen == [1, 1, 1]
    assert torch.get_num_threads() == 2


def test_synthetic_field_restores_threads_on_error(two_threads, monkeypatch):
    def boom(x):
        raise RuntimeError("cos")

    monkeypatch.setattr(torch, "cos", boom)
    with pytest.raises(RuntimeError, match="cos"):
        bench.synthetic_field(N, 3, n_test=100)
    assert torch.get_num_threads() == 2


def test_setup_sha_B_identical_across_processes():
    # Five fresh processes at 2 torch threads, started together (host load raised
    # the variant rate on the device box), MKL left at its default code path.
    env = {k: v for k, v in os.environ.items() if k not in ("MKL_CBWR", "OMP_NUM_THREADS")}
    cmd = [sys.executable, os.path.join(SCRIPTS, "bench_gp_precond.py"), "setup"]
    cmd += ["--n", str(N), "--threads", "2"]
    procs = [
        subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
        for _ in range(5)
    ]
    rows = []
    for p in procs:
        out, err = p.communicate(timeout=300)
        assert p.returncode == 0, err
        rows += [json.loads(line[7:]) for line in out.splitlines() if line.startswith("RESULT ")]
    assert len(rows) == 5 and {r["kind"] for r in rows} == {"setup"}
    assert {r["threads"] for r in rows} == {2}  # the outer count, restored after the build
    assert len({r["sha_B"] for r in rows}) == 1
    assert len({r["sha_y"] for r in rows}) == 1
    assert len({r["sha_ft"] for r in rows}) == 1
    y = bench.synthetic_field(N, 3, noise=1e-2)[1]
    assert rows[0]["sha_B"] == bench.input_sha(y)
