#!/usr/bin/env python3
"""Isolated 4-way benchmark for dijkstra-pa:
  1. Pure Python (heapq + CSR adjacency)
  2. dijkstra-pa single-call (CPython + .so)
  3. dijkstra-pa loop-template batch (CPython + .so)
  4. Pure Pa standalone binary (Native, zero Python)
Plus A* heuristic comparison on the exact same 10,000-node / 39,600-edge weighted road grid.
"""
from __future__ import annotations

import math
from pathlib import Path
import tempfile

from _common import (
    compile_bench_targets,
    ensure_native_built,
    find_pac,
    print_4way_table,
    run_pure_pa_binary,
    run_py_worker,
)

GRID_W = 100
NUM_NODES = GRID_W * GRID_W
NUM_QUERIES = 100
TRIALS = 3

PY_COMMON = f"""
from array import array
import heapq
import json
import math
import time

GRID_W = {GRID_W}
NUM_NODES = {NUM_NODES}
NUM_QUERIES = {NUM_QUERIES}


def make_grid_data():
    n = NUM_NODES
    xs = array("d", [0.0]) * n
    ys = array("d", [0.0]) * n
    srcs = array("q")
    dsts = array("q")
    ws = array("d")
    state = 123456789
    mask = 0x7FFFFFFF
    for r in range(GRID_W):
        for c in range(GRID_W):
            u = r * GRID_W + c
            xs[u] = float(c)
            ys[u] = float(r)
            if c + 1 < GRID_W:
                state = (state * 1103515245 + 12345) & mask
                w = 1.0 + (state % 400) * 0.001
                srcs.append(u)
                dsts.append(u + 1)
                ws.append(w)
            if r + 1 < GRID_W:
                state = (state * 1103515245 + 12345) & mask
                w = 1.0 + (state % 400) * 0.001
                srcs.append(u)
                dsts.append(u + GRID_W)
                ws.append(w)
    q_srcs = array("q")
    q_dsts = array("q")
    for i in range(NUM_QUERIES):
        state = (state * 1103515245 + 12345) & mask
        s = state % n
        state = (state * 1103515245 + 12345) & mask
        t = state % n
        q_srcs.append(s)
        q_dsts.append(t)
    return xs, ys, srcs, dsts, ws, q_srcs, q_dsts
"""

WORKER_PURE_PY = PY_COMMON + """
xs, ys, srcs, dsts, ws, q_srcs, q_dsts = make_grid_data()
adj = [[] for _ in range(NUM_NODES)]
for u, v, w in zip(srcs, dsts, ws):
    adj[u].append((v, w))
    adj[v].append((u, w))


def py_dijkstra(src, dst):
    if src == dst:
        return 0.0
    dist = [math.inf] * NUM_NODES
    dist[src] = 0.0
    pq = [(0.0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if u == dst:
            return d
        if d > dist[u]:
            continue
        for v, w in adj[u]:
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    return -1.0


t0 = time.perf_counter()
checksum = 0.0
for s, t in zip(q_srcs, q_dsts):
    checksum += py_dijkstra(s, t)
ms = (time.perf_counter() - t0) * 1000.0
print(json.dumps({"ms": ms, "rss_mb": peak_rss_mb(), "checksum": checksum}))
"""

WORKER_SINGLE = PY_COMMON + """
sys.path.insert(0, sys.argv[1])
from dijkstra_pa import CSRGraph

xs, ys, srcs, dsts, ws, q_srcs, q_dsts = make_grid_data()
g = CSRGraph.from_edge_arrays(NUM_NODES, srcs, dsts, ws, undirected=True, coords=(xs, ys))
mode = sys.argv[2]

t0 = time.perf_counter()
checksum = 0.0
if mode == "astar":
    for s, t in zip(q_srcs, q_dsts):
        d, _ = g.astar(s, t, metric="euclidean", scale=1.0)
        checksum += d
else:
    for s, t in zip(q_srcs, q_dsts):
        checksum += g.shortest_distance(s, t)
ms = (time.perf_counter() - t0) * 1000.0
print(json.dumps({"ms": ms, "rss_mb": peak_rss_mb(), "checksum": checksum}))
"""

WORKER_BATCH = PY_COMMON + """
import importlib.util
sys.path.insert(0, sys.argv[1])
from dijkstra_pa import CSRGraph

spec = importlib.util.spec_from_file_location("custom_batch", sys.argv[2])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

xs, ys, srcs, dsts, ws, q_srcs, q_dsts = make_grid_data()
g = CSRGraph.from_edge_arrays(NUM_NODES, srcs, dsts, ws, undirected=True, coords=(xs, ys))
use_astar = int(sys.argv[3])
out_dists = array("d", [0.0]) * NUM_QUERIES

t0 = time.perf_counter()
mod.batch_route_with_budget(
    g._indptr,
    g._indices,
    g._weights,
    g.num_nodes,
    g._xs,
    g._ys,
    0,
    1.0,
    q_srcs,
    q_dsts,
    0.0,
    use_astar,
    out_dists,
)
ms = (time.perf_counter() - t0) * 1000.0
checksum = sum(out_dists)
print(json.dumps({"ms": ms, "rss_mb": peak_rss_mb(), "checksum": checksum}))
"""

PURE_PA_BENCH_TEMPLATE = """
from libpa.time import now_ns
from dijkstra import (
    CSRGraphView,
    CoordsView,
    SearchScratch,
    batch_astar_p2p,
    batch_dijkstra_p2p,
    build_csr,
)


def main() -> int:
    w = __GRID_W__
    n = w * w
    nq = __NUM_QUERIES__
    m = 2 * w * (w - 1)
    src_e = [0] * m
    dst_e = [0] * m
    wt_e = [0.0] * m
    xs = [0.0] * n
    ys = [0.0] * n
    state = 123456789
    mask = 2147483647
    idx = 0
    for r in range(w):
        for c in range(w):
            u = r * w + c
            xs[u] = float(c)
            ys[u] = float(r)
            if c + 1 < w:
                state = (state * 1103515245 + 12345) & mask
                src_e[idx] = u
                dst_e[idx] = u + 1
                wt_e[idx] = 1.0 + float(state % 400) * 0.001
                idx = idx + 1
            if r + 1 < w:
                state = (state * 1103515245 + 12345) & mask
                src_e[idx] = u
                dst_e[idx] = u + w
                wt_e[idx] = 1.0 + float(state % 400) * 0.001
                idx = idx + 1
    q_srcs = [0] * nq
    q_dsts = [0] * nq
    for i in range(nq):
        state = (state * 1103515245 + 12345) & mask
        q_srcs[i] = state % n
        state = (state * 1103515245 + 12345) & mask
        q_dsts[i] = state % n

    total = m * 2
    indptr = [0] * (n + 1)
    indices = [0] * total
    weights = [0.0] * total
    build_csr(
        num_nodes=n,
        src_edges=src_e,
        dst_edges=dst_e,
        edge_weights=wt_e,
        undirected=1,
        out_indptr=mut(indptr),
        out_indices=mut(indices),
        out_weights=mut(weights),
    )
    g = CSRGraphView(indptr=indptr, indices=indices, weights=weights, num_nodes=n)
    coords = CoordsView(xs=xs, ys=ys, metric=0, scale=1.0)
    dist = [0.0] * n
    parent = [-1] * n
    seen = [0] * n
    hnode = [0] * n
    hprio = [0.0] * n
    hpos = [-1] * n
    scratch = SearchScratch(
        dist=dist,
        parent=parent,
        seen=seen,
        heap_node=hnode,
        heap_prio=hprio,
        heap_pos=hpos,
    )
    out_d = [0.0] * nq
    out_a = [0.0] * nq

    t0 = now_ns()
    g1 = batch_dijkstra_p2p(g=g, srcs=q_srcs, dsts=q_dsts, start_gen=0, scratch=mut(scratch), out_dists=mut(out_d))
    t1 = now_ns()
    batch_astar_p2p(g=g, coords=coords, srcs=q_srcs, dsts=q_dsts, start_gen=g1, scratch=mut(scratch), out_dists=mut(out_a))
    t2 = now_ns()

    sd = 0.0
    sa = 0.0
    for i in range(nq):
        sd = sd + out_d[i]
        sa = sa + out_a[i]
    d_ms = float(t1 - t0) / 1000000.0
    a_ms = float(t2 - t1) / 1000000.0
    print(d_ms)
    print(sd)
    print(a_ms)
    print(sa)
    return 0
"""


def main() -> None:
    pac = find_pac()
    pkg_dir, py_root = ensure_native_built("dijkstra-pa")
    pure_src = (
        PURE_PA_BENCH_TEMPLATE
        .replace("__GRID_W__", str(GRID_W))
        .replace("__NUM_QUERIES__", str(NUM_QUERIES))
    )
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        loop_so, pure_bin = compile_bench_targets(pac, pkg_dir, pure_src, tmp_path)

        py_ms, py_rss, py_rec = run_py_worker(WORKER_PURE_PY, [], trials=TRIALS)
        s_ms, s_rss, s_rec = run_py_worker(WORKER_SINGLE, [str(py_root), "dijkstra"], trials=TRIALS)
        b_ms, b_rss, b_rec = run_py_worker(WORKER_BATCH, [str(py_root), str(loop_so), "0"], trials=TRIALS)
        sa_ms, sa_rss, sa_rec = run_py_worker(WORKER_SINGLE, [str(py_root), "astar"], trials=TRIALS)
        ba_ms, ba_rss, ba_rec = run_py_worker(WORKER_BATCH, [str(py_root), str(loop_so), "1"], trials=TRIALS)

        # Pure Pa: take median of in-process query timers across TRIALS runs + Peak RSS
        pa_d_times: list[float] = []
        pa_a_times: list[float] = []
        pa_rss_vals: list[float] = []
        pa_sd = 0.0
        pa_sa = 0.0
        for _ in range(TRIALS):
            _wall, rss_mb, stdout = run_pure_pa_binary(pure_bin, trials=1)
            lines = stdout.splitlines()
            pa_d_times.append(float(lines[0]))
            pa_sd = float(lines[1])
            pa_a_times.append(float(lines[2]))
            pa_sa = float(lines[3])
            pa_rss_vals.append(rss_mb)
        pa_d_times.sort()
        pa_a_times.sort()
        pa_rss_vals.sort()
        pa_d_ms = pa_d_times[len(pa_d_times) // 2]
        pa_a_ms = pa_a_times[len(pa_a_times) // 2]
        pa_rss = pa_rss_vals[len(pa_rss_vals) // 2]

        ref = float(py_rec["checksum"])
        for name, val in [
            ("dijkstra-pa single", float(s_rec["checksum"])),
            ("dijkstra-pa batch", float(b_rec["checksum"])),
            ("Pure Pa Dijkstra", pa_sd),
            ("dijkstra-pa A* single", float(sa_rec["checksum"])),
            ("dijkstra-pa A* batch", float(ba_rec["checksum"])),
            ("Pure Pa A*", pa_sa),
        ]:
            assert math.isclose(val, ref, rel_tol=1e-9, abs_tol=1e-6), (
                f"Parity mismatch in {name}: got {val}, expected {ref}"
            )

        print(f"Parity verified across all 6 modes (checksum={ref:.6f})\n")
        print_4way_table(
            workload=f"100x100 weighted road grid ({NUM_NODES:,} nodes, 39,600 directed edges), {NUM_QUERIES} OD Dijkstra queries",
            trials=TRIALS,
            rows=[
                ("Pure Python (`heapq` + adjacency list)", "CPython", py_ms, py_rss),
                ("`dijkstra-pa` single-call (`shortest_distance`)", "CPython + `.so`", s_ms, s_rss),
                ("`dijkstra-pa` `loop-template` batch (Dijkstra)", "CPython + `.so`", b_ms, b_rss),
                ("Pure Pa Standalone (`pac build --mode prod`)", "Native (No Python)", pa_d_ms, pa_rss),
            ],
        )
        print("\n### Euclidean A* on the Exact Same 100 OD Queries (Same Optimal Distances)")
        print(f"- `dijkstra-pa` single-call A* (`astar`): **{sa_ms:.2f} ms** (**{py_ms / sa_ms:.1f}x** vs Pure Python Dijkstra, Peak RSS {sa_rss:.1f} MB)")
        print(f"- `dijkstra-pa` `loop-template` batch A*: **{ba_ms:.2f} ms** (**{py_ms / ba_ms:.1f}x** vs Pure Python Dijkstra, Peak RSS {ba_rss:.1f} MB)")
        print(f"- Pure Pa Standalone A*: **{pa_a_ms:.2f} ms** (**{py_ms / pa_a_ms:.1f}x** vs Pure Python Dijkstra, Peak RSS {pa_rss:.1f} MB)")


if __name__ == "__main__":
    main()
