# hnsw-pa

> **Origin & Attribution**: Clean-room pure-Pa implementation of Hierarchical Navigable Small World (HNSW) graphs (*Malkov & Yashunin, IEEE TPAMI 2018*, Algorithms 1, 2, 4 & 5 — hierarchical greedy descent, bounded beam search, diversity-aware heuristic neighbor selection with `keep_pruned`, bidirectional linking, and O(1) epoch-stamped visited tracking). Zero external runtime dependencies, zero pointer chasing, zero GC, MIT licensed.

Fast, zero-dependency flat-array HNSW approximate nearest neighbor (ANN) vector index compiled from pure [Pa](https://github.com/palang-dev/pa) (`>=0.1.6` with SIMD `dot()`/`l2_sq()` vector reductions) via LLVM into a **62 KB** `cp311-abi3` native wheel (plus `cp310`).

- **3 Distance Metrics**: Euclidean (`l2`), Cosine (`cosine`), and Inner Product (`ip` / `dot`) over compact `float32` vectors with `float64` distance accumulation.
- **Zero-Copy Flat-Array Layout**: Dense layer-0 adjacency, pooled upper layers, interleaved cache-line-friendly node metadata, and O(1) epoch-stamped visited array.
- **Production Features**: Auto-growing buffers, soft deletion (`mark_deleted`), zero-copy batch insert & batch kNN search, SHA-256 integrity-checked binary `save()` / `load()`, and a customizable **RAG metadata-filtered search** `loop-template/`.

## Install

```bash
pip install hnsw-pa
```

## Benchmark vs. Pure Python (Isolated 4-Way, Linux x86_64)

Workload: Cosine top-10 ANN search over `5,000 × 32-D float32` vectors, `100` queries (`M=16`, `ef_construction=100`, `ef_search=64`), 3-run median, **100.0% Recall@10 (1000/1000)** vs exact brute-force ground truth, 100% bit-exact parity across all 3 HNSW modes (`chk=2533630`).

| Implementation | Runtime | Median Time | Speedup | Peak RSS |
|---|---|---:|---:|---:|
| Pure Python (exact Cosine brute-force) | CPython | 2456.00 ms | 1.0x | 23.4 MB |
| Python + `hnsw-pa` (per-query `search`) | CPython + Pa | 3.46 ms | **708.8x** | 25.4 MB |
| Python + `hnsw-pa` (`search_batch_buffers`) | CPython + Pa | 2.09 ms | **1177.6x** | 25.3 MB |
| Pure Pa binary (`hnsw_search_batch`) | Native (no Python) | 1.98 ms | **1239.8x** | **5.9 MB** |

> *32-D single-core latency: **~19.8 µs/query (~50,500 QPS)** in pure Pa / **~20.9 µs/query** via Python batch buffers. On **384-D LLM embeddings** (`5,000 × 384-D float32`, `100` queries, SIMD `dot()`): **6.62 ms total (`66.2 µs/query`, ~15,100 QPS, ~2,316x vs pure Python, 100.0% Recall@10)**. Reproduce: `python benchmarks/bench_hnsw.py`*

## Quick Start (Python)

```python
import hnsw_pa as hp

# Create a 384-D cosine index (works with Python lists, array('f'), or NumPy float32 buffers)
idx = hp.HNSWIndex(dim=384, metric="cosine", m=16, ef_construction=100, ef_search=64)
idx.add_batch(embeddings)                       # auto-grows capacity seamlessly

hits = idx.search(query_vec, k=10)              # [SearchHit(id=..., distance=...), ...]
batch_hits = idx.search_batch(query_vecs, k=10) # one native call for all queries

idx.mark_deleted(42)                            # soft-delete without rebuilding the graph
idx.save("my_index.hnsw")                       # compact binary file with SHA-256 footer
reloaded = hp.HNSWIndex.load("my_index.hnsw")   # verified zero-pickle reload
```

## Pure Pa Static Import (Zero Python Runtime)

`hnsw-pa` registers its pure Pa core (`pa/hnsw.pa`) via the `pa_lang.libs` entry point:

```python
from hnsw import hnsw_init, hnsw_add_batch, hnsw_search_batch, hnsw_mark_deleted, hnsw_stats
```

## Metadata-Filtered RAG Search (`loop-template/`)

Edit the marked loop body in `loop-template/custom_batch.pa` to apply custom tenant/tag/timestamp predicates and distance cutoffs directly inside native code with zero Python round-trips:

```bash
cd packages/hnsw-pa/loop-template
pac build --shared --mode prod -I ../pa custom_batch.pa -o custom_batch.so
```
