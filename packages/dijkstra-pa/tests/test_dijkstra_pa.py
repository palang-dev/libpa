"""Differential, persistence, security, and loop-template E2E tests for dijkstra-pa."""
from __future__ import annotations

from array import array
import heapq
import importlib.util
import math
from pathlib import Path
import random
import shutil
import subprocess
import sys

import pytest

import dijkstra_pa
from dijkstra_pa import CSRGraph, _native, build_csr

PKG_ROOT = Path(__file__).resolve().parents[1]


def _ref_dijkstra(num_nodes: int, adj: list[list[tuple[int, float]]], src: int) -> list[float]:
    dist = [math.inf] * num_nodes
    dist[src] = 0.0
    pq: list[tuple[float, int]] = [(0.0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        for v, w in adj[u]:
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    return dist


def _verify_path_weight(adj: list[list[tuple[int, float]]], path: list[int], expected_dist: float) -> None:
    assert len(path) >= 1
    total = 0.0
    for u, v in zip(path, path[1:]):
        best = min(w for nxt, w in adj[u] if nxt == v)
        total += best
    assert math.isclose(total, expected_dist, rel_tol=1e-9, abs_tol=1e-9)


def _make_random_graph(
    num_nodes: int, num_edges: int, seed: int, undirected: bool = False
) -> tuple[CSRGraph, list[list[tuple[int, float]]]]:
    rng = random.Random(seed)
    edges: list[tuple[int, int, float]] = []
    adj: list[list[tuple[int, float]]] = [[] for _ in range(num_nodes)]
    for _ in range(num_edges):
        u = rng.randrange(num_nodes)
        v = rng.randrange(num_nodes)
        w = round(rng.uniform(0.0, 20.0), 4)
        edges.append((u, v, w))
        adj[u].append((v, w))
        if undirected:
            adj[v].append((u, w))
    return CSRGraph.from_edges(num_nodes, edges, undirected=undirected), adj


def _make_grid_graph(
    rows: int, cols: int, seed: int = 42, jitter: float = 0.4
) -> tuple[CSRGraph, list[list[tuple[int, float]]]]:
    rng = random.Random(seed)
    n = rows * cols
    xs = [0.0] * n
    ys = [0.0] * n
    edges: list[tuple[int, int, float]] = []
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for r in range(rows):
        for c in range(cols):
            u = r * cols + c
            xs[u] = float(c)
            ys[u] = float(r)
            if c + 1 < cols:
                w = 1.0 + rng.uniform(0.0, jitter)
                edges.append((u, u + 1, w))
                adj[u].append((u + 1, w))
                adj[u + 1].append((u, w))
            if r + 1 < rows:
                w = 1.0 + rng.uniform(0.0, jitter)
                edges.append((u, u + cols, w))
                adj[u].append((u + cols, w))
                adj[u + cols].append((u, w))
    g = CSRGraph.from_edges(n, edges, undirected=True, coords=(xs, ys))
    return g, adj


@pytest.mark.parametrize("undirected", [False, True])
def test_differential_random_graphs_dijkstra_and_sssp(undirected: bool) -> None:
    g, adj = _make_random_graph(80, 320, seed=101 if undirected else 7, undirected=undirected)
    rng = random.Random(999)
    srcs = [rng.randrange(g.num_nodes) for _ in range(25)]
    dsts = [rng.randrange(g.num_nodes) for _ in range(25)]

    batch = g.batch_shortest_distance(srcs, dsts)
    for idx, (s, t) in enumerate(zip(srcs, dsts)):
        ref = _ref_dijkstra(g.num_nodes, adj, s)
        d_single = g.shortest_distance(s, t)
        d_path, path = g.shortest_path(s, t)
        if math.isinf(ref[t]):
            assert math.isinf(d_single)
            assert math.isinf(d_path)
            assert math.isinf(batch[idx])
            assert path == []
        else:
            assert math.isclose(d_single, ref[t], rel_tol=1e-9, abs_tol=1e-9)
            assert math.isclose(d_path, ref[t], rel_tol=1e-9, abs_tol=1e-9)
            assert math.isclose(batch[idx], ref[t], rel_tol=1e-9, abs_tol=1e-9)
            assert path[0] == s and path[-1] == t
            _verify_path_weight(adj, path, d_path)

    # Full SSSP verification
    sssp = g.single_source_all(0)
    ref0 = _ref_dijkstra(g.num_nodes, adj, 0)
    for v in range(g.num_nodes):
        if math.isinf(ref0[v]):
            assert math.isinf(sssp.distances[v])
            assert sssp.path_to(v) == []
        else:
            assert math.isclose(sssp.distances[v], ref0[v], rel_tol=1e-9, abs_tol=1e-9)
            p = sssp.path_to(v)
            assert p[0] == 0 and p[-1] == v
            _verify_path_weight(adj, p, sssp.distances[v])


def test_astar_euclidean_optimality_and_pruning() -> None:
    g, adj = _make_grid_graph(30, 30, seed=12, jitter=0.35)
    # Center (15, 15) to east edge (15, 28): Dijkstra expands isotropically; A* shoots east
    src, dst = 15 * 30 + 15, 15 * 30 + 28
    d_dijk, p_dijk, exp_dijk = g.shortest_path(src, dst, return_expanded=True)
    d_ast, p_ast, exp_ast = g.astar(src, dst, metric="euclidean", scale=1.0, return_expanded=True)
    assert math.isclose(d_dijk, d_ast, rel_tol=1e-9, abs_tol=1e-9)
    _verify_path_weight(adj, p_dijk, d_dijk)
    _verify_path_weight(adj, p_ast, d_ast)
    # Admissible Euclidean heuristic must explore far fewer nodes than blind Dijkstra
    assert exp_ast < exp_dijk // 2

    # Batch A* matches batch Dijkstra
    rng = random.Random(55)
    srcs = [rng.randrange(g.num_nodes) for _ in range(40)]
    dsts = [rng.randrange(g.num_nodes) for _ in range(40)]
    bd = g.batch_shortest_distance(srcs, dsts)
    ba = g.batch_astar_distance(srcs, dsts, metric="euclidean", scale=1.0)
    for d1, d2 in zip(bd, ba):
        assert math.isclose(d1, d2, rel_tol=1e-9, abs_tol=1e-9)


def test_astar_haversine_geo_routing() -> None:
    # 4-city geo graph (lat, lon) with road distances slightly >= great-circle meters
    # Tokyo, Yokohama, Nagoya, Osaka
    lats = [35.6762, 35.4437, 35.1815, 34.6937]
    lons = [139.6503, 139.6380, 136.9066, 135.5023]
    edges = [
        (0, 1, 30_000.0),
        (1, 2, 310_000.0),
        (2, 3, 175_000.0),
        (0, 2, 350_000.0),
        (0, 3, 550_000.0),
    ]
    g = CSRGraph.from_edges(4, edges, undirected=True, coords=(lats, lons))
    d_dijk, p_dijk = g.shortest_path(0, 3)
    d_ast, p_ast = g.astar(0, 3, metric="haversine", scale=1.0)
    assert math.isclose(d_dijk, 515_000.0, abs_tol=1e-6)
    assert math.isclose(d_ast, d_dijk, abs_tol=1e-6)
    assert p_dijk == [0, 1, 2, 3]
    assert p_ast == [0, 1, 2, 3]


def test_multi_source_voronoi_and_reachable_within() -> None:
    g, adj = _make_random_graph(60, 220, seed=31, undirected=True)
    sources = [3, 17, 42, 17]  # deliberate duplicate source
    ms = g.multi_source_all(sources)

    refs = {s: _ref_dijkstra(g.num_nodes, adj, s) for s in set(sources)}
    for v in range(g.num_nodes):
        best = min(refs[s][v] for s in refs)
        if math.isinf(best):
            assert math.isinf(ms.distances[v])
            assert ms.nearest_source[v] == -1
            assert ms.path_to(v) == []
        else:
            assert math.isclose(ms.distances[v], best, rel_tol=1e-9, abs_tol=1e-9)
            ns = int(ms.nearest_source[v])
            assert ns in refs
            assert math.isclose(refs[ns][v], best, rel_tol=1e-9, abs_tol=1e-9)
            p = ms.path_to(v)
            assert p[0] == ns and p[-1] == v
            _verify_path_weight(adj, p, ms.distances[v])

    # Bounded-radius isochrone check
    max_d = 12.0
    reached = g.reachable_within(3, max_d)
    ref3 = refs[3]
    expected = sorted((v, d) for v, d in enumerate(ref3) if d <= max_d)
    assert len(reached) == len(expected)
    # Returned order is sorted by non-decreasing distance
    for a, b in zip(reached, reached[1:]):
        assert a[1] <= b[1] + 1e-12
    reached_map = dict(reached)
    for v, d in expected:
        assert math.isclose(reached_map[v], d, rel_tol=1e-9, abs_tol=1e-9)


def test_edge_cases_zero_weight_cycles_self_loops_multiedges_empty() -> None:
    # Empty 0-node graph
    g0 = CSRGraph.from_edges(0, [])
    assert g0.num_nodes == 0 and g0.num_edges == 0
    assert g0.to_bytes() == CSRGraph.from_bytes(g0.to_bytes()).to_bytes()

    # Zero-weight cycle + self-loop + parallel edges
    edges = [
        (0, 0, 0.0),
        (0, 1, 0.0),
        (1, 0, 0.0),
        (1, 2, 10.0),
        (1, 2, 1.5),
        (1, 2, 4.0),
        (2, 3, 0.0),
    ]
    g = CSRGraph.from_edges(4, edges, undirected=False)
    d, path = g.shortest_path(0, 3)
    assert math.isclose(d, 1.5, abs_tol=1e-12)
    assert path == [0, 1, 2, 3]
    assert g.shortest_path(2, 2) == (0.0, [2])


def test_binary_persistence_roundtrip_and_corruption(tmp_path: Path) -> None:
    g, _ = _make_grid_graph(12, 12, seed=77)
    out_file = tmp_path / "road_net.padj"
    g.save(out_file)
    g2 = CSRGraph.load(out_file)
    assert g2.num_nodes == g.num_nodes
    assert g2.num_edges == g.num_edges
    assert g2.has_coords
    assert g2.shortest_path(0, 143) == g.shortest_path(0, 143)
    assert g2.astar(0, 143) == g.astar(0, 143)

    # Without coords
    g_nc, _ = _make_random_graph(20, 60, seed=5)
    raw = g_nc.to_bytes()
    g_nc2 = CSRGraph.from_bytes(raw)
    assert not g_nc2.has_coords
    assert g_nc2.shortest_path(0, 19) == g_nc.shortest_path(0, 19)

    # Corrupt / truncated payloads rejected
    with pytest.raises(ValueError, match="Truncated"):
        CSRGraph.from_bytes(b"PADJ")
    with pytest.raises(ValueError, match="magic"):
        CSRGraph.from_bytes(b"BADMAGIC" + raw[8:])
    with pytest.raises(ValueError, match="Corrupt"):
        CSRGraph.from_bytes(raw[:-4])


def test_adversarial_inputs_and_native_safety() -> None:
    # Negative, NaN, Inf weights rejected
    with pytest.raises(ValueError):
        CSRGraph.from_edges(3, [(0, 1, -1.0)])
    with pytest.raises(ValueError):
        CSRGraph.from_edges(3, [(0, 1, math.nan)])
    with pytest.raises(ValueError):
        CSRGraph.from_edges(3, [(0, 1, math.inf)])
    with pytest.raises(ValueError):
        CSRGraph.from_edges(3, [(0, 5, 1.0)])
    with pytest.raises(ValueError):
        CSRGraph(3, [0, 2, 1, 2], [1, 2], [1.0, 1.0])  # non-monotonic indptr

    g = CSRGraph.from_edges(3, [(0, 1, 1.0), (1, 2, 2.0)])
    with pytest.raises(ValueError):
        g.set_coords([0.0, math.nan, 2.0], [0.0, 1.0, 2.0])
    with pytest.raises(ValueError):
        g.astar(0, 2)  # no coords attached
    with pytest.raises(ValueError):
        g.shortest_path(-1, 2)
    with pytest.raises(ValueError):
        g.shortest_path(0, 3)
    with pytest.raises(ValueError):
        g.reachable_within(0, -0.5)
    with pytest.raises(ValueError):
        g.reachable_within(0, math.nan)

    # Direct native binding checks: read-only bytes to writable span & dtype mismatch
    indptr, indices, weights = build_csr(3, [0, 1], [1, 2], [1.0, 2.0])
    ro_bytes = b"\x00" * 24
    with pytest.raises((TypeError, BufferError)):
        _native.build_csr_native(
            3, array("q", [0]), array("q", [1]), array("d", [1.0]), 0, ro_bytes, indices, weights
        )
    wrong_dtype = array("f", [1.0, 2.0])  # float32 instead of float64
    with pytest.raises((TypeError, ValueError, BufferError)):
        _native.validate_csr_native(indptr, indices, wrong_dtype, 3)


def test_pa_lib_dir_exists() -> None:
    pa_dir = Path(dijkstra_pa.pa_lib_dir())
    assert pa_dir.is_dir()
    assert (pa_dir / "dijkstra.pa").is_file()
    assert dijkstra_pa._pa_libs_dir() == str(pa_dir)


def test_loop_template_end_to_end(tmp_path: Path) -> None:
    pac = shutil.which("pac")
    if not pac:
        cand = Path(sys.executable).parent / ("pac.exe" if sys.platform == "win32" else "pac")
        if cand.is_file():
            pac = str(cand)
    if not pac:
        pytest.skip("pac compiler not on PATH")

    template_pa = PKG_ROOT / "loop-template" / "custom_batch.pa"
    pa_inc = Path(dijkstra_pa.pa_lib_dir())
    suffix = ".pyd" if sys.platform == "win32" else ".so"
    out_ext = tmp_path / f"custom_batch{suffix}"
    subprocess.run(
        [pac, "build", "--shared", "--mode", "prod", "-I", str(pa_inc), str(template_pa), "-o", str(out_ext)],
        check=True,
    )
    spec = importlib.util.spec_from_file_location("custom_batch", str(out_ext))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    g, _ = _make_grid_graph(10, 10, seed=7)
    srcs = array("q", [0, 0, 5, 90])
    dsts = array("q", [99, 12, 45, 99])
    out_dists = array("d", [0.0]) * len(srcs)
    budget = 25.0
    count = mod.batch_route_with_budget(
        g._indptr,
        g._indices,
        g._weights,
        g.num_nodes,
        g._xs,
        g._ys,
        0,
        1.0,
        srcs,
        dsts,
        budget,
        1,
        out_dists,
    )
    ref = g.batch_shortest_distance(srcs, dsts)
    expected_ok = sum(1 for d in ref if d <= budget)
    assert count == expected_ok
    for got, exp in zip(out_dists, ref):
        if exp <= budget:
            assert math.isclose(got, exp, rel_tol=1e-9, abs_tol=1e-9)
        else:
            assert got == -1.0
