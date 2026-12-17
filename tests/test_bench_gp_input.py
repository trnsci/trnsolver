"""CPU tests for the host input of scripts/bench_gp_precond.py (#163).

On the trn2 host (AVX-512, torch +cpu with MKL), the first float64 torch.cos
call in a process gave a different y in 8 of 31 fresh processes at 2 threads.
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
