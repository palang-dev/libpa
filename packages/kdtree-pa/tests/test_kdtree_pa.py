"""Differential, edge-case, adversarial, and loop-template E2E tests for kdtree-pa."""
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

import kdtree_pa
from kdtree_pa import KDTree2D, KDTree3D, _native

PKG_DIR = Path(__file__).resolve().parent.parent
SHARED_EXT = ".pyd" if sys.platform == "win32" else ".so"


def ref_knn_2d(xs: list[float], ys: list[float], qx: float, qy: float, k: int) -> list[tuple[int, float]]:
    scored = [((qx - xs[i]) ** 2 + (qy - ys[i]) ** 2, i) for i in range(len(xs))]
    scored.sort()
    return [(i, math.sqrt(d2)) for d2, i in scored[:k]]


def ref_knn_3d(
    xs: list[float], ys: list[float], zs: list[float], qx: float, qy: float, qz: float, k: int
) -> list[tuple[int, float]]:
    scored = [
        ((qx - xs[i]) ** 2 + (qy - ys[i]) ** 2 + (qz - zs[i]) ** 2, i)
        for i in range(len(xs))
    ]
    scored.sort()
    return [(i, math.sqrt(d2)) for d2, i in scored[:k]]


def test_package_name_and_pa_libs_entry():
    assert kdtree_pa.__name__ == "kdtree_pa"
    pa_dir = Path(kdtree_pa._pa_libs_dir())
    assert (pa_dir / "kdtree.pa").is_file()


def test_2d_differential_random_nearest_knn_radius():
    rng = random.Random(42)
    n = 300
    xs = [rng.uniform(-100.0, 100.0) for _ in range(n)]
    ys = [rng.uniform(-100.0, 100.0) for _ in range(n)]
    tree = KDTree2D(xs, ys)
    assert len(tree) == n

    for _ in range(40):
        qx, qy = rng.uniform(-110.0, 110.0), rng.uniform(-110.0, 110.0)
        ref = ref_knn_2d(xs, ys, qx, qy, 7)

        idx, dist = tree.query(qx, qy)
        assert idx == ref[0][0]
        assert math.isclose(dist, ref[0][1], abs_tol=1e-12)

        k_idx, k_dist = tree.query_knn(qx, qy, 7)
        assert k_idx == [i for i, _ in ref]
        for d, (_, rd) in zip(k_dist, ref):
            assert math.isclose(d, rd, abs_tol=1e-12)

        radius = 25.0
        r_idx, r_dist = tree.query_radius(qx, qy, radius)
        expected_r = sorted(
            i for i in range(n) if (qx - xs[i]) ** 2 + (qy - ys[i]) ** 2 <= radius * radius
        )
        assert sorted(r_idx) == expected_r
        for idx_i, d in zip(r_idx, r_dist):
            assert math.isclose(d, math.hypot(qx - xs[idx_i], qy - ys[idx_i]), abs_tol=1e-12)


def test_3d_differential_random_nearest_knn_radius():
    rng = random.Random(1337)
    n = 250
    xs = [rng.uniform(-50.0, 50.0) for _ in range(n)]
    ys = [rng.uniform(-50.0, 50.0) for _ in range(n)]
    zs = [rng.uniform(-50.0, 50.0) for _ in range(n)]
    tree = KDTree3D(xs, ys, zs)
    assert len(tree) == n

    for _ in range(30):
        qx, qy, qz = rng.uniform(-60.0, 60.0), rng.uniform(-60.0, 60.0), rng.uniform(-60.0, 60.0)
        ref = ref_knn_3d(xs, ys, zs, qx, qy, qz, 5)

        idx, dist = tree.query(qx, qy, qz)
        assert idx == ref[0][0]
        assert math.isclose(dist, ref[0][1], abs_tol=1e-12)

        k_idx, k_dist = tree.query_knn(qx, qy, qz, 5)
        assert k_idx == [i for i, _ in ref]
        for d, (_, rd) in zip(k_dist, ref):
            assert math.isclose(d, rd, abs_tol=1e-12)

        radius = 20.0
        r_idx, _ = tree.query_radius(qx, qy, qz, radius)
        expected_r = sorted(
            i for i in range(n)
            if (qx - xs[i]) ** 2 + (qy - ys[i]) ** 2 + (qz - zs[i]) ** 2 <= radius * radius
        )
        assert sorted(r_idx) == expected_r


def test_duplicates_ties_and_large_radius_growth():
    # Heavy duplicate coordinates stress-test 3-way Dutch National Flag partition
    xs = [0.0] * 100 + [1.0] * 100
    ys = [0.0] * 100 + [0.0] * 100
    tree = KDTree2D(xs, ys)
    # Deterministic lowest-index tie-break
    idx, dist = tree.query(0.0, 0.0)
    assert idx == 0 and dist == 0.0
    # Radius search exceeding initial 64-slot buffer must grow & return all 200
    r_idx, _ = tree.query_radius(0.0, 0.0, 2.0)
    assert len(r_idx) == 200
    assert sorted(r_idx) == list(range(200))


def test_batch_zero_copy_2d_and_3d():
    tree2 = KDTree2D([0.0, 5.0, 10.0], [0.0, 5.0, 10.0])
    qx = array.array("d", [0.2, 9.8, 4.9])
    qy = array.array("d", [0.1, 10.1, 5.2])
    oi = array.array("q", [0] * 3)
    od = array.array("d", [0.0] * 3)
    ri, rd = tree2.query_batch(qx, qy, out_indices=oi, out_dists=od)
    assert ri is oi and rd is od
    assert list(oi) == [0, 2, 1]

    tree3 = KDTree3D([0.0, 10.0], [0.0, 10.0], [0.0, 10.0])
    ri3, rd3 = tree3.query_batch([9.0, 0.5], [9.0, 0.5], [9.0, 0.5])
    assert list(ri3) == [1, 0]
    assert math.isclose(rd3[0], math.sqrt(3.0), abs_tol=1e-12)


def test_adversarial_inputs_and_buffer_safety():
    # Empty tree
    empty2 = KDTree2D([], [])
    assert len(empty2) == 0
    assert empty2.query_radius(0.0, 0.0, 1.0) == ([], [])
    with pytest.raises(ValueError):
        empty2.query(0.0, 0.0)

    # Non-finite coordinates during build or query
    with pytest.raises(ValueError):
        KDTree2D([0.0, float("nan")], [0.0, 1.0])
    with pytest.raises(ValueError):
        KDTree3D([0.0], [float("inf")], [0.0])

    tree = KDTree2D([0.0, 1.0], [0.0, 1.0])
    with pytest.raises(ValueError):
        tree.query(float("nan"), 0.0)
    with pytest.raises(ValueError):
        tree.query_radius(0.0, 0.0, -1.0)
    with pytest.raises(ValueError):
        tree.query_knn(0.0, 0.0, 0)

    # Read-only buffer passed to writable span in _native
    tx, ty, tidx = tree.tree_buffers
    ro_f64 = memoryview(bytes(8)).cast("d")
    with pytest.raises((BufferError, TypeError)):
        _native.nearest_2d_export(tx, ty, tidx, 0.0, 0.0, ro_f64)

    # Mismatched dtype (int64 instead of float64)
    bad_dtype = array.array("q", [0])
    with pytest.raises((TypeError, ValueError)):
        _native.nearest_2d_export(tx, ty, tidx, 0.0, 0.0, bad_dtype)

    # Overlapping/aliased buffer in build_2d_export
    buf = array.array("d", [1.0, 2.0])
    idx = array.array("q", [0, 0])
    with pytest.raises((BufferError, ValueError)):
        _native.build_2d_export(buf, buf, idx)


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
    assert so_path.is_file()

    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    mod = importlib.import_module("custom_batch")

    tree = KDTree2D([0.0, 10.0, 20.0], [0.0, 10.0, 20.0])
    tx, ty, tidx = tree.tree_buffers

    qx = array.array("d", [0.1, 5.0, 19.9])
    qy = array.array("d", [0.1, 5.0, 20.2])
    out_q = array.array("q", [0] * 3)
    out_n = array.array("q", [0] * 3)
    out_d = array.array("d", [0.0] * 3)

    hits = mod.match_within_radius_2d(tx, ty, tidx, qx, qy, 1.0, out_q, out_n, out_d)
    assert hits == 2
    assert list(out_q[:hits]) == [0, 2]
    assert list(out_n[:hits]) == [0, 2]
    assert math.isclose(out_d[0], math.hypot(0.1, 0.1), abs_tol=1e-12)

    # Invalid negative max_dist must return -1 safely
    assert mod.match_within_radius_2d(tx, ty, tidx, qx, qy, -0.5, out_q, out_n, out_d) == -1
