# `bm25-pa`

[![PyPI version](https://img.shields.io/pypi/v/bm25-pa?style=flat-square&color=C4B5FD&labelColor=111113)](https://pypi.org/project/bm25-pa/)
[![Python 3.10-3.14](https://img.shields.io/pypi/pyversions/bm25-pa?style=flat-square&color=52525B&labelColor=111113)](https://pypi.org/project/bm25-pa/)
[![License: MIT](https://img.shields.io/badge/license-MIT-52525B?style=flat-square&labelColor=111113)](https://github.com/palang-dev/libpa/blob/main/LICENSE)
[![Docs](https://img.shields.io/badge/docs-palang.dev%2Flibpa-C4B5FD?style=flat-square&labelColor=111113)](https://palang.dev/libpa.html)

Fast, pre-compiled LLVM native **Okapi BM25 lexical scoring and top-K ranking** over flat CSR token corpora with pre-allocated buffers (up to **54.8&times;** faster than pure Python, **8.2 MB** standalone Peak RSS) for Python 3.10–3.14+ and [Pa](https://palang.dev/)—zero compiler setup, zero `ctypes` boilerplate, `.pyi` type stubs included.

> **Origin & Attribution**
> - **Algorithm**: Standard Okapi BM25 scoring (Robertson &amp; Zaragoza, 2009) with non-negative Robertson–Sparck Jones / Lucene IDF (`log(1 + (N - df + 0.5) / (df + 0.5))`), ASCII-lowercased 64-bit FNV-1a tokenization, and in-place min-heap top-K selection.
> - **Implementation**: 100% clean-room implementation from scratch in pure **Pa** (`.pa`) — zero C/C++ boilerplate, zero per-document heap allocations, contiguous CSR layout, compiled via LLVM `-O2`.
> - **License**: MIT

## Benchmark vs. Original

**Workload**: Boosted Okapi BM25 **top-10 ranking** over **20,000 flat CSR documents** (`800,000` uint64 tokens, 5-term query, per-doc boost multiplier + `min_score` filter), verified for 100% identical top-10 `(doc_index, score)` output across all four runs.  
**Environment**: Linux x86-64 · CPython 3.12 · `pac 0.1.3 --mode prod` · isolated subprocess per mode, 3-run median (`time.perf_counter` + `resource.getrusage` Peak RSS).

| Implementation | Runtime | Median Time | Speedup | Peak RSS |
|---|---|---:|---:|---:|
| Pure Python (`for` loop + `heapq`) | CPython | 157.39 ms | 1.0x | 27.9 MB |
| `bm25-pa` single-call (`bm25_score_doc`) | CPython + `.so` | 24.47 ms | **6.4x** | 27.8 MB |
| `loop-template` batch (`custom_batch.boosted_topk_batch`) | CPython + `.so` | **2.87 ms** | **54.8x** | 27.9 MB |
| Pure Pa Standalone (`pac build --mode prod`) | Native (No Python) | **10.17 ms** | **15.5x** | **8.2 MB** |

> *Note: The 800,000-token `uint64` CSR corpus itself occupies ~6.4 MB of RAM. CPython rows include both the ~19 MB interpreter baseline and the corpus buffer; Pure Pa Standalone includes full corpus generation, scoring, top-10 ranking, and OS process startup with only ~1.8 MB overhead above the corpus array (**8.2 MB** Peak RSS).*

Reproduce locally:

```bash
python benchmarks/bench_bm25.py
```

---

## Quick Usage

### 1. Python (Pre-compiled `.so` / `.pyd`, Zero `ctypes`)

```bash
pip install bm25-pa
```

```python
from bm25_pa import BM25Index

idx = BM25Index([
    "Pa programming language compiles Python syntax via LLVM",
    "Okapi BM25 lexical scoring over flat CSR token corpora",
    "Zero copy buffer protocol eliminates Python loop overhead",
])

top = idx.top_k("BM25 CSR LLVM", k=2)   # [(doc_idx, score), ...]
all_scores = idx.score_all("LLVM")      # array('d', [...])
```

### 2. Pure Pa Standalone (Zero Python Runtime)

After `pip install bm25-pa` (via the `pa_lang.libs` entry point) or with `-I packages/bm25-pa/pa`:

```python
from bm25 import bm25_idf, bm25_score_batch, bm25_topk_batch, tokenize_hash_bytes
```

```bash
pac build --mode prod main.pa -o app
```

### 3. Custom Batch Loop (`loop-template/`)

To fuse BM25 scoring with metadata boosts, recency decay, or filtering in native code, edit only the marked loop body in [`loop-template/custom_batch.pa`](./loop-template/custom_batch.pa) and compile directly to an importable `.so`:

```bash
cd packages/bm25-pa/loop-template
pac build --shared --mode prod -I ../pa custom_batch.pa -o custom_batch.so
```
