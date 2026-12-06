#!/usr/bin/env python3
"""Isolated 4-way benchmark for kdtree-pa."""
from __future__ import annotations

import tempfile
from pathlib import Path

from _common import (
    compile_bench_targets,
    ensure_native_built,
    find_pac,
    print_4way_table,
    run_pure_pa_binary,
    run_py_worker,
)

N_POINTS = 20_000
N_QUERIES = 50_000
MAX_DIST = 1.5
TRIALS = 3

WORKER_CODE = r'''
import array, json, math, time

mode, py_root, loop_dir, n_pts, n_q, max_dist = (
    sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6])
)


def gen_coords(n: int, seed: int) -> tuple[array.array, array.array]:
    xs, ys = array.array("d", [0.0] * n), array.array("d", [0.0] * n)
    s = seed
    for i in range(n):
        s = (s * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        xs[i] = float(s & 0xFFFFFF) / 16777216.0 * 1000.0
        s = (s * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        ys[i] = float(s & 0xFFFFFF) / 16777216.0 * 1000.0
    return xs, ys


px, py = gen_coords(n_pts, 123456789)
qx, qy = gen_coords(n_q, 987654321)

if mode == "python":
    pts = [(px[i], py[i], i) for i in range(n_pts)]
    tx, ty, tidx = [0.0] * n_pts, [0.0] * n_pts, [0] * n_pts

    def py_build(lo: int, hi: int, dep: int) -> None:
        if lo >= hi:
            return
        sub = pts[lo:hi]
        sub.sort(key=(lambda p: p[0]) if (dep & 1) == 0 else (lambda p: p[1]))
        pts[lo:hi] = sub
        mid = lo + (hi - lo) // 2
        tx[mid], ty[mid], tidx[mid] = pts[mid]
        py_build(lo, mid, dep + 1)
        py_build(mid + 1, hi, dep + 1)

    py_build(0, n_pts, 0)
    max_d2 = max_dist * max_dist
    t0 = time.perf_counter()
    hits = []
    for i in range(n_q):
        x0, y0 = qx[i], qy[i]
        stack = [(0, n_pts, 0, 0.0)]
        best_idx, best_d2 = -1, 1e308
        while stack:
            lo, hi, dep, lb = stack.pop()
            if lb > best_d2:
                continue
            mid = lo + (hi - lo) // 2
            dx, dy = x0 - tx[mid], y0 - ty[mid]
            d2 = dx * dx + dy * dy
            if d2 < best_d2 or (d2 == best_d2 and (best_idx < 0 or tidx[mid] < best_idx)):
                best_d2, best_idx = d2, tidx[mid]
            diff = dx if (dep & 1) == 0 else dy
            n_lo, n_hi, f_lo, f_hi = (lo, mid, mid + 1, hi) if diff < 0.0 else (mid + 1, hi, lo, mid)
            pd2 = diff * diff
            if f_lo < f_hi and pd2 <= best_d2:
                stack.append((f_lo, f_hi, dep + 1, pd2))
            if n_lo < n_hi:
                stack.append((n_lo, n_hi, dep + 1, 0.0))
        if best_d2 <= max_d2:
            hits.append((i, best_idx, round(math.sqrt(best_d2), 5)))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
elif mode == "single":
    sys.path.insert(0, py_root)
    from kdtree_pa import KDTree2D
    tree = KDTree2D(px, py)
    t0 = time.perf_counter()
    hits = []
    for i in range(n_q):
        idx, dist = tree.query(qx[i], qy[i])
        if dist <= max_dist:
            hits.append((i, idx, round(dist, 5)))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
elif mode == "loop_template":
    sys.path.insert(0, py_root)
    sys.path.insert(0, loop_dir)
    import custom_batch
    from kdtree_pa import KDTree2D
    tree = KDTree2D(px, py)
    tx, ty, tidx = tree.tree_buffers
    out_q, out_n, out_d = array.array("q", [0] * n_q), array.array("q", [0] * n_q), array.array("d", [0.0] * n_q)
    t0 = time.perf_counter()
    n_hits = custom_batch.match_within_radius_2d(tx, ty, tidx, qx, qy, max_dist, out_q, out_n, out_d)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    hits = [(out_q[i], out_n[i], round(out_d[i], 5)) for i in range(n_hits)]
else:
    raise SystemExit(f"unknown mode: {mode}")

print(json.dumps({"ms": elapsed_ms, "rss_mb": peak_rss_mb(), "hits": len(hits), "sample": hits[:5]}))
'''

PURE_PA_BENCH = f'''from kdtree import build_kdtree_2d, nearest_2d


def _fill_lcg(xs, ys, n, seed) -> void:
    s = uint(seed)
    mul = uint(6364136223846793005)
    inc = uint(1442695040888963407)
    mask = uint(0xFFFFFF)
    for i in range(n):
        s = s * mul + inc
        xs[i] = float(s & mask) / 16777216.0 * 1000.0
        s = s * mul + inc
        ys[i] = float(s & mask) / 16777216.0 * 1000.0


def main() -> int:
    n_pts = {N_POINTS}
    n_q = {N_QUERIES}
    px = [0.0] * n_pts
    py = [0.0] * n_pts
    idx = [0] * n_pts
    qx = [0.0] * n_q
    qy = [0.0] * n_q
    _fill_lcg(xs=mut(px), ys=mut(py), n=n_pts, seed=123456789)
    _fill_lcg(xs=mut(qx), ys=mut(qy), n=n_q, seed=987654321)
    build_kdtree_2d(xs=mut(px), ys=mut(py), idx=mut(idx))
    max_d2 = {MAX_DIST} * {MAX_DIST}
    hits = 0
    for i in range(n_q):
        h = nearest_2d(xs=px, ys=py, idx=idx, qx=qx[i], qy=qy[i])
        if h.dist2 <= max_d2:
            hits += 1
    print(hits)
    return 0
'''


def main() -> None:
    pac = find_pac()
    pkg_dir, py_root = ensure_native_built("kdtree-pa")
    with tempfile.TemporaryDirectory() as tmp:
        _, pure_bin = compile_bench_targets(pac, pkg_dir, PURE_PA_BENCH, Path(tmp))
        args_base = [str(py_root), tmp, str(N_POINTS), str(N_QUERIES), str(MAX_DIST)]
        py_ms, py_rss, py_rec = run_py_worker(WORKER_CODE, ["python", *args_base], TRIALS)
        sg_ms, sg_rss, sg_rec = run_py_worker(WORKER_CODE, ["single", *args_base], TRIALS)
        lt_ms, lt_rss, lt_rec = run_py_worker(WORKER_CODE, ["loop_template", *args_base], TRIALS)
        pa_ms, pa_rss, pa_out = run_pure_pa_binary(pure_bin, TRIALS)

    assert py_rec["hits"] == sg_rec["hits"] == lt_rec["hits"] == int(pa_out)
    assert py_rec["sample"] == sg_rec["sample"] == lt_rec["sample"]
    print_4way_table(
        f"{N_QUERIES:,} 2D nearest-neighbor radius matches (dist <= {MAX_DIST}) over {N_POINTS:,}-point KD-Tree ({py_rec['hits']:,} matches)",
        TRIALS,
        [
            ("Pure Python (balanced KD-Tree `for` loop)", "CPython", py_ms, py_rss),
            ("`kdtree-pa` single-call (`tree.query`)", "CPython + `.so`", sg_ms, sg_rss),
            ("`loop-template` batch (`custom_batch.match_within_radius_2d`)", "CPython + `.so`", lt_ms, lt_rss),
            ("Pure Pa Standalone (`pac build --mode prod`)", "Native (No Python)", pa_ms, pa_rss),
        ],
    )


if __name__ == "__main__":
    main()
