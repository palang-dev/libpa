"""Differential, lower-bound invariant, adversarial, and loop-template E2E tests for dtw-pa."""
from __future__ import annotations

import array
import importlib
import math
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import dtw_pa
from dtw_pa import _native, dtw_batch, dtw_distance, dtw_nearest, lb_keogh, lb_keogh_envelope

PKG_DIR = Path(__file__).resolve().parent.parent
SHARED_EXT = ".pyd" if sys.platform == "win32" else ".so"


def ref_dtw(a: list[float], b: list[float], window: int = -1) -> float:
    n, m = len(a), len(b)
    w = max(n, m) if window < 0 else max(window, abs(n - m))
    dp = [[math.inf] * (m + 1) for _ in range(n + 1)]
    dp[0][0] = 0.0
    for i in range(1, n + 1):
        for j in range(max(1, i - w), min(m, i + w) + 1):
            cost = (a[i - 1] - b[j - 1]) ** 2
            dp[i][j] = cost + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])
    return math.sqrt(dp[n][m])


def test_package_name_and_pa_libs_entry():
    assert dtw_pa.__name__ == "dtw_pa"
    assert (Path(dtw_pa._pa_libs_dir()) / "dtw.pa").is_file()


@pytest.mark.parametrize("window", [-1, 0, 2, 5])
def test_dtw_differential_and_lb_keogh_invariant(window: int):
    rng = random.Random(42 + window)
    a = [rng.uniform(-5.0, 5.0) for _ in range(25)]
    b = [rng.uniform(-5.0, 5.0) for _ in range(25)]
    c = [rng.uniform(-5.0, 5.0) for _ in range(19)]

    got_ab = dtw_distance(a, b, window=window)
    assert math.isclose(got_ab, ref_dtw(a, b, window), rel_tol=1e-12, abs_tol=1e-12)

    got_ac = dtw_distance(a, c, window=window)
    assert math.isclose(got_ac, ref_dtw(a, c, window), rel_tol=1e-12, abs_tol=1e-12)

    if window >= 0:
        up, lo = lb_keogh_envelope(a, window)
        lb = lb_keogh(b, up, lo)
        assert 0.0 <= lb <= got_ab + 1e-12


def test_batch_and_nearest_parity():
    rng = random.Random(7)
    query = [math.sin(i * 0.25) for i in range(32)]
    cands = [[math.sin(i * 0.25 + k * 0.3) + rng.uniform(-0.1, 0.1) for i in range(32)] for k in range(30)]
    dists = dtw_batch(query, cands, window=4)
    expected = [ref_dtw(query, c, 4) for c in cands]
    for g, e in zip(dists, expected):
        assert math.isclose(g, e, abs_tol=1e-12)

    best_i, best_d = dtw_nearest(query, cands, window=4)
    exp_i = min(range(len(expected)), key=lambda i: expected[i])
    assert best_i == exp_i
    assert math.isclose(best_d, expected[exp_i], abs_tol=1e-12)


def test_adversarial_inputs_and_buffer_safety():
    with pytest.raises(ValueError):
        dtw_distance([], [1.0])
    with pytest.raises(ValueError):
        dtw_distance([1.0, float("nan")], [1.0, 2.0])
    with pytest.raises(ValueError):
        dtw_distance([1.0, float("inf")], [1.0, 2.0])
    with pytest.raises(ValueError):
        lb_keogh_envelope([1.0, 2.0], -1)
    with pytest.raises(ValueError):
        dtw_nearest([1.0], [])

    # Read-only buffer passed to writable span
    q = array.array("d", [1.0, 2.0])
    ro = memoryview(bytes(16)).cast("d")
    out = array.array("d", [0.0, 0.0])
    with pytest.raises((BufferError, TypeError)):
        _native.lb_keogh_envelope_export(q, 1, ro, out)

    # Mismatched dtype
    bad = array.array("q", [1, 2])
    with pytest.raises((TypeError, ValueError)):
        _native.dtw_distance_export(bad, q, -1)

    # Aliased output buffers
    with pytest.raises((BufferError, ValueError)):
        _native.lb_keogh_envelope_export(q, 1, q, out)


def test_loop_template_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pac = (
        os.environ.get("PA_PAC")
        or shutil.which("pac")
        or str(PKG_DIR.parent.parent.parent / "pa" / ".venv" / "bin" / "pac")
    )
    so_path = tmp_path / f"custom_batch{SHARED_EXT}"
    subprocess.run(
        [
            pac, "build", "--shared", "--mode", "prod",
            "-I", str(PKG_DIR / "pa"),
            str(PKG_DIR / "loop-template" / "custom_batch.pa"),
            "-o", str(so_path),
        ],
        check=True,
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    mod = importlib.import_module("custom_batch")

    query = array.array("d", [0.0, 1.0, 2.0, 3.0])
    seqs = [
        [0.0, 1.0, 2.1, 3.0],
        [9.0, 9.0, 9.0, 9.0],
        [0.1, 1.0, 2.0, 2.9],
    ]
    corpus = array.array("d", [v for s in seqs for v in s])
    offsets = array.array("q", [0, 4, 8, 12])
    out_i = array.array("q", [0] * 3)
    out_d = array.array("d", [0.0] * 3)

    hits = mod.filter_similar_series(query, corpus, offsets, 1, 0.5, out_i, out_d)
    assert hits == 2
    assert list(out_i[:hits]) == [0, 2]
    assert mod.filter_similar_series(query, corpus, offsets, 1, -1.0, out_i, out_d) == -1
