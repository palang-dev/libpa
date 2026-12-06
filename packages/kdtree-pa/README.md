# `kdtree-pa`

[![PyPI version](https://img.shields.io/pypi/v/kdtree-pa?style=flat-square&color=C4B5FD&labelColor=111113)](https://pypi.org/project/kdtree-pa/)
[![Python 3.10-3.14](https://img.shields.io/pypi/pyversions/kdtree-pa?style=flat-square&color=52525B&labelColor=111113)](https://pypi.org/project/kdtree-pa/)
[![License: MIT](https://img.shields.io/badge/license-MIT-52525B?style=flat-square&labelColor=111113)](https://github.com/palang-dev/libpa/blob/main/LICENSE)
[![Docs](https://img.shields.io/badge/docs-palang.dev%2Flibpa-C4B5FD?style=flat-square&labelColor=111113)](https://palang.dev/libpa.html)

Fast, pre-compiled LLVM native **flat-array 2D/3D spatial KD-Tree** for nearest-neighbor, kNN, and radius search with zero pointer chasing (up to **62.9&times;** faster than pure Python, **2.9 MB** standalone Peak RSS) for Python 3.10–3.14+ and [Pa](https://palang.dev/)—zero compiler setup, zero `ctypes` boilerplate, `.pyi` type stubs included.

> **Origin & Attribution**
> - **Algorithm**: Classic Bentley (1975) spatial KD-Tree stored in an implicit balanced median flat-array layout (built iteratively via 3-way Dutch National Flag Quickselect; queried iteratively with explicit stack lower-bound pruning and zero per-query heap allocations).
> - **Implementation**: 100% clean-room implementation from scratch in pure **Pa** (`.pa`) — zero C/C++ boilerplate, zero pointer chasing, zero garbage collection, compiled via LLVM `-O2`.
> - **License**: MIT

## Benchmark vs. Original

**Workload**: **50,000 2D nearest-neighbor radius matches** (`dist <= 1.5`, `6,107` matches) against a balanced **20,000-point KD-Tree**, verified for 100% identical `(query_idx, neighbor_idx, distance)` output across all four runs.  
**Environment**: Linux x86-64 · CPython 3.12 · `pac 0.1.3 --mode prod` · isolated subprocess per mode, 3-run median (`time.perf_counter` + `resource.getrusage` Peak RSS).

| Implementation | Runtime | Median Time | Speedup | Peak RSS |
|---|---|---:|---:|---:|
| Pure Python (balanced KD-Tree `for` loop) | CPython | 1,306.57 ms | 1.0x | 21.7 MB |
| `kdtree-pa` single-call (`tree.query`) | CPython + `.so` | 80.00 ms | **16.3x** | 19.2 MB |
| `loop-template` batch (`custom_batch.match_within_radius_2d`) | CPython + `.so` | **20.77 ms** | **62.9x** | 20.5 MB |
| Pure Pa Standalone (`pac build --mode prod`) | Native (No Python) | **30.08 ms** | **43.4x** | **2.9 MB** |

> *Note: CPython rows include the ~18 MB interpreter baseline; Pure Python compares against the exact same balanced flat-array KD-Tree algorithm (not naive O(N&sup2;)). The Pure Pa Standalone row includes full point generation, tree build, 50,000 queries, and OS process startup while dropping Peak RSS to **2.9 MB**.*

Reproduce locally:

```bash
python benchmarks/bench_kdtree.py
```

---

## Quick Usage

### 1. Python (Pre-compiled `.so` / `.pyd`, Zero `ctypes`)

```bash
pip install kdtree-pa
```

```python
from kdtree_pa import KDTree2D, KDTree3D

tree = KDTree2D([0.0, 10.0, 2.0, 5.0], [0.0, 10.0, 3.0, 5.0])
idx, dist = tree.query(2.1, 2.9)             # (2, ~0.1414)
idxs, dists = tree.query_knn(2.1, 2.9, k=3)  # 3 nearest neighbors sorted ascending
r_idxs, r_dists = tree.query_radius(0.0, 0.0, 4.0)

tree3 = KDTree3D([0.0, 1.0, 5.0], [0.0, 2.0, 5.0], [0.0, 3.0, 5.0])
idx3, dist3 = tree3.query(1.1, 1.9, 3.1)
```

### 2. Pure Pa Standalone (Zero Python Runtime)

After `pip install kdtree-pa` (via the `pa_lang.libs` entry point) or with `-I packages/kdtree-pa/pa`:

```python
from kdtree import build_kdtree_2d, nearest_2d, knn_2d, radius_2d
```

```bash
pac build --mode prod main.pa -o app
```

### 3. Custom Batch Loop (`loop-template/`)

To fuse batch spatial queries with custom threshold or scoring logic in native code, edit only the marked loop body in [`loop-template/custom_batch.pa`](./loop-template/custom_batch.pa) and compile directly to an importable `.so`:

```bash
cd packages/kdtree-pa/loop-template
pac build --shared --mode prod -I ../pa custom_batch.pa -o custom_batch.so
```
