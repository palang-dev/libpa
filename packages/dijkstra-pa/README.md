# dijkstra-pa

Fast, zero-dependency compressed sparse row (CSR) graph shortest-path engine for **Python** (`pip install dijkstra-pa`, `import dijkstra_pa`) and **pure Pa** (`from dijkstra import CSRGraphView, dijkstra_p2p, astar_p2p`).

> **Origin & Attribution**
> Clean-room pure-Pa implementation of Dijkstra's shortest-path algorithm (E. W. Dijkstra, 1959) and A* search (Hart, Nilsson & Raphael, 1968) over Compressed Sparse Row (CSR) adjacency arrays using a cache-friendly 4-ary indexed binary heap and O(1) generation-tagged scratch reuse. Built with zero third-party or GPL source code, zero runtime dependencies, zero-copy `pa-compiler v0.1.6` view `@struct`s (`CSRGraphView`, `CoordsView`, `SearchScratch`), deterministic memory layout, and MIT license.

## Features

- **Native O(V + E) CSR construction & validation** (`CSRGraph.from_edges`, `CSRGraph.from_edge_arrays`, `build_csr`).
- **Point-to-point Dijkstra & A\*** (`shortest_path`, `shortest_distance`, `astar`) with early exit, **4-ary indexed min-heap**, and **O(1) generation-tagged scratch reset** (no O(V) zeroing between queries).
- **Euclidean 2D & Haversine Great-Circle A\*** (`metric="euclidean"` / `metric="haversine"`, configurable `scale`) for both grids and real-world GPS road networks.
- **Single-source all-targets (`single_source_all`)** & **Multi-source Voronoi (`multi_source_all`)** with `.path_to(target)` path reconstruction.
- **Bounded-radius isochrones (`reachable_within`)** returning `(node, distance)` sorted by distance in O(visited log visited).
- **Batch OD queries (`batch_shortest_distance`, `batch_astar_distance`)** executing all origin-destination pairs in a single native C-extension call.
- **Zero-dependency binary persistence (`save` / `load` / `to_bytes` / `from_bytes`)** with portable little-endian header validation.
- **Dual Python + Pure Pa**: ships a ~55 KB `cp311-abi3` / `cp310` native wheel plus bundled pure `.pa` sources via the `pa_lang.libs` entry point.

## Benchmark vs. Pure Python

Workload: **100×100 weighted road grid (10,000 nodes, 39,600 directed edges), 100 OD Dijkstra queries** (isolated subprocess per mode, 3-run median, 100% distance parity verified across all modes).

| Implementation | Runtime | Median Time | Speedup | Peak RSS |
|---|---|---:|---:|---:|
| Pure Python (`heapq` + adjacency list) | CPython | 675.90 ms | 1.0x | 22.0 MB |
| `dijkstra-pa` single-call (`shortest_distance`) | CPython + `.so` | 36.18 ms | **18.7x** | 20.7 MB |
| `dijkstra-pa` `loop-template` batch (Dijkstra) | CPython + `.so` | 36.81 ms | **18.4x** | 20.7 MB |
| Pure Pa Standalone (`pac build --mode prod`) | Native (No Python) | 38.54 ms | **17.5x** | **4.0 MB** |

**Euclidean A\* on the exact same 100 OD queries** (100% identical optimal distances):

| Implementation | Runtime | Median Time | Speedup vs. Py Dijkstra | Peak RSS |
|---|---|---:|---:|---:|
| `dijkstra-pa` single-call A\* (`astar`) | CPython + `.so` | 24.99 ms | **27.0x** | 20.7 MB |
| `dijkstra-pa` `loop-template` batch A\* | CPython + `.so` | 26.37 ms | **25.6x** | 20.8 MB |
| Pure Pa Standalone A\* (`pac build --mode prod`) | Native (No Python) | 23.81 ms | **28.4x** | **4.0 MB** |

*RSS note: Python modes include the ~16–20 MB CPython interpreter baseline plus pre-allocated CSR arrays; the Pure Pa standalone binary runs without Python at 4.0 MB Peak RSS.*

Reproduce locally:
```bash
python benchmarks/bench_dijkstra.py
```

## Quick Start (Python)

```bash
pip install dijkstra-pa
```

```python
from dijkstra_pa import CSRGraph

# Build a weighted graph with optional (x, y) or (lat, lon) coordinates
g = CSRGraph.from_edges(
    num_nodes=4,
    edges=[
        (0, 1, 30_000.0),
        (1, 2, 310_000.0),
        (2, 3, 175_000.0),
        (0, 2, 350_000.0),
    ],
    undirected=True,
    coords=(
        [35.6762, 35.4437, 35.1815, 34.6937],  # lat
        [139.6503, 139.6380, 136.9066, 135.5023],  # lon
    ),
)

# Point-to-point Dijkstra & Haversine A*
dist, path = g.shortest_path(0, 3)
dist_a, path_a = g.astar(0, 3, metric="haversine")

# Multi-source nearest-facility routing (Voronoi)
ms = g.multi_source_all([0, 3])
print(ms.nearest_source, ms.path_to(2))

# Bounded-radius reachability (sorted by distance)
nearby = g.reachable_within(0, max_dist=360_000.0)

# Batch OD distances in one native call
dists = g.batch_astar_distance([0, 1], [3, 3], metric="haversine")

# Binary persistence (zero dependencies)
g.save("road_network.padj")
g2 = CSRGraph.load("road_network.padj")
```

## Pure Pa Usage

```python
from dijkstra import CSRGraphView, SearchScratch, build_csr, dijkstra_p2p
```

Compile any pure Pa program against `dijkstra-pa` with:
```bash
pac build --mode prod -I "$(python -c 'import dijkstra_pa; print(dijkstra_pa.pa_lib_dir())')" my_router.pa
```

## Custom Batch Routing (`loop-template/`)

Need custom SLA caps, dynamic edge penalties, or hybrid A\*/Dijkstra dispatch in native code? Edit `# === BEGIN USER LOOP BODY ===` in `loop-template/custom_batch.pa` and compile directly to a Python extension:

```bash
pac build --shared --mode prod -I packages/dijkstra-pa/pa packages/dijkstra-pa/loop-template/custom_batch.pa -o custom_batch.so
```
