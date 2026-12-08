<p align="center">
  <img src="https://raw.githubusercontent.com/palang-dev/pa/main/site/pa-icon-128.png" alt="libpa — Pa Language native packages" width="64" height="64" />
</p>

<h1 align="center">libpa — Native LLVM Packages for Python &amp; Pa</h1>

<p align="center">
  Pre-compiled, zero-compiler <code>*-pa</code> PyPI wheels for Python hot loops (up to <strong>1,240&times;</strong> faster than pure Python, <strong>1.7 MB</strong> standalone Peak RSS) — plus zero-dependency static modules for pure <a href="https://palang.dev/">Pa</a> projects.
</p>

<p align="center">
  <a href="https://pypi.org/project/levenshtein-pa/"><img src="https://img.shields.io/pypi/v/levenshtein-pa?label=levenshtein-pa&style=flat-square&color=C4B5FD&labelColor=111113" alt="levenshtein-pa PyPI" /></a>
  <a href="https://pypi.org/project/levenshtein-pa/"><img src="https://img.shields.io/pypi/pyversions/levenshtein-pa?style=flat-square&color=52525B&labelColor=111113" alt="Python 3.10-3.14" /></a>
  <a href="https://github.com/palang-dev/libpa/blob/main/LICENSE"><img src="https://img.shields.io/github/license/palang-dev/libpa?style=flat-square&color=52525B&labelColor=111113" alt="MIT License" /></a>
  <a href="https://palang.dev/libpa.html"><img src="https://img.shields.io/badge/docs-palang.dev%2Flibpa-C4B5FD?style=flat-square&labelColor=111113" alt="libpa docs" /></a>
</p>

<p align="center">
  <a href="https://palang.dev/libpa.html">Package Portal</a> ·
  <a href="https://palang.dev/">Pa Language</a> ·
  <a href="https://github.com/palang-dev/pa">Pa Compiler</a> ·
  <a href="https://palang.dev/quickstart.html">Quickstart</a>
</p>

---

## Packages

| Package | PyPI Install | Import | Status | Highlights |
| --- | --- | --- | --- | --- |
| [**`levenshtein-pa`**](./packages/levenshtein-pa/README.md) | `pip install levenshtein-pa` | `import levenshtein_pa` | **Published (`0.1.1`)** | Wagner–Fischer Levenshtein edit distance + FNV-1a 64-bit hash; **40.5&times;** single-call, **530.0&times;** batch (`loop-template`), **1.7 MB** standalone Peak RSS |
| [**`utm-pa`**](./packages/utm-pa/README.md) | `pip install utm-pa` | `import utm_pa` | **Published (`0.1.0`)** | WGS84 Transverse Mercator lat/lon &harr; UTM projection with Norway/Svalbard exceptions &amp; zero-copy batch arrays; **20.7&times;** batch (`loop-template`), **2.3 MB** standalone Peak RSS |
| [**`kdtree-pa`**](./packages/kdtree-pa/README.md) | `pip install kdtree-pa` | `import kdtree_pa` | **Published (`0.1.0`)** | Flat-array 2D/3D spatial KD-Tree (nearest, kNN, radius) with zero pointer chasing; **16.3&times;** single-call, **62.9&times;** batch (`loop-template`), **2.9 MB** standalone Peak RSS |
| [**`bm25-pa`**](./packages/bm25-pa/README.md) | `pip install bm25-pa` | `import bm25_pa` | **Published (`0.1.0`)** | Okapi BM25 lexical scoring &amp; min-heap top-K ranking over flat CSR token corpora; **6.4&times;** single-call, **54.8&times;** batch (`loop-template`), **8.2 MB** standalone Peak RSS |
| [**`dtw-pa`**](./packages/dtw-pa/README.md) | `pip install dtw-pa` | `import dtw_pa` | **Published (`0.1.0`)** | 1D Dynamic Time Warping with Sakoe–Chiba band, LB_Keogh pruning &amp; early abandoning (`pa_lang.pep517`); **21.1&times;** single-call, **84.0&times;** batch, **2.7 MB** standalone Peak RSS |
| [**`ahocorasick-pa`**](./packages/ahocorasick-pa/README.md) | `pip install ahocorasick-pa` | `import ahocorasick_pa` | **Ready (`0.1.0`)** | Flat-array Aho–Corasick multi-pattern DFA matcher (`pa_lang.pep517`); **10.1&times;** single-call, **48.7&times;** batch, **2.9 MB** standalone Peak RSS |
| [**`fft-pa`**](./packages/fft-pa/README.md) | `pip install fft-pa` | `import fft_pa` | **Ready (`0.1.0`)** | Iterative Radix-2 Cooley–Tukey FFT/IFFT, Hann windowing &amp; batch STFT (`pa_lang.pep517`); **8.1&times;** single-call, **74.7&times;** batch, **3.6 MB** standalone Peak RSS |
| [**`bloom-pa`**](./packages/bloom-pa/README.md) | `pip install bloom-pa` | `import bloom_pa` | **Ready (`0.1.0`)** | Bloom Filter, HyperLogLog &amp; Count-Min Sketch over flat zero-copy buffers (`pa_lang.pep517`); **75.5&times;** batch, **81.6&times;** pure Pa (**2.2 MB** Peak RSS) |
| [**`geohash-pa`**](./packages/geohash-pa/README.md) | `pip install geohash-pa` | `import geohash_pa` | **Ready (`0.1.0`)** | WGS84 Base32 Geohash encode/decode, 8-neighbors &amp; zero-copy batch ops (`pa_lang.pep517`); **17.0&times;** batch, **2.9 MB** standalone Peak RSS |
| [**`hnsw-pa`**](./packages/hnsw-pa/README.md) | `pip install hnsw-pa` | `import hnsw_pa` | **Ready (`0.1.0`)** | Flat-array SIMD HNSW ANN vector index (L2/Cosine/IP, heuristic pruning, soft delete, SHA-256 binary save/load, `pa_lang.pep517`); **708.8&times;** single, **1,177.6&times;** batch, **1,239.8&times;** pure Pa (**2,316&times;** at 384-D, **100% Recall@10**, **5.9 MB** RSS, **62 KB** wheel) |
| [**`dijkstra-pa`**](./packages/dijkstra-pa/README.md) | `pip install dijkstra-pa` | `import dijkstra_pa` | **Ready (`0.1.0`)** | CSR graph shortest-path engine (4-ary indexed heap, O(1) gen-reset, Dijkstra, Euclidean/Haversine A\*, multi-source Voronoi, isochrones, binary persistence, `pa_lang.pep517` + v0.1.6 view `@struct`); **18.7&times;** Dijkstra, **27.0&times;** single / **28.4&times;** pure Pa A\* (**4.0 MB** RSS, **55 KB** wheel) |

### Zero-Libc Standalone Tools & Daemons (`--backend fast`)

| Tool | Build | Binaries | Status | Highlights |
| --- | --- | --- | --- | --- |
| [**`pa-rag`**](./packages/pa-rag/README.md) | `./packages/pa-rag/build.sh --install` | `pa-ragd` (**42 KB**), `pa-search` (**58 KB**) | **Ready** | Pure-Pa zero-libc multi-workgroup resident RAG daemon (`fs_mmap_ro` + UTF-8 Bi-gram BM25 + live synonyms across code, logs, docs & chat) + global CLI `pa-search` with `--agent` low-token mode & offline `fs_mmap_ro` fallback; **0.50 ms** cold startup (**3.7&times;** faster than `rg`), **1.96–6.13 ms** end-to-end search |

---

## Design Principles

- **Zero syntax sugar, zero implicit magic**: Every kernel is flat, deterministic, and auditable with standard `ast.parse`.
- **Single source of truth**: `packages/<name>-pa/pa/` holds 100% pure `.pa` kernels (no `@export`, no Python runtime dependency). `packages/<name>-pa/binding/` is a thin `@export` layer compiled with `pac build --shared`.
- **1:1 intuitive PyPI naming**: `pip install <name>-pa` → `import <name>_pa` (e.g., `pip install levenshtein-pa` → `import levenshtein_pa`). Each package ships pre-compiled platform wheels so end users need neither `pa-compiler` nor LLVM, while also registering a `pa_lang.libs` entry point for zero-config static imports in pure Pa projects.
- **Eliminate Python `for`-loop overhead (`pa-py` 4-Tier Ladder)**: Prebuilt `libpa` wheels are **Tier 1** of Pa's Python acceleration ladder (followed by **Tier 2** `from pa_lang import pa` fast-lane `pa.map`/`filter`/`reduce` for stateless single-expression `lambda`s). When a hot loop becomes stateful or needs early exits, each sub-package ships a **Tier 3** `loop-template/` with pre-wired zero-copy In/Out buffers so you (or your AI agent) can edit only the inner `.pa` loop and compile a custom `.so`/`.pyd` in one command.
- **Hardened Memory & Boundary Safety**: Compiled with `pac build --shared --abi3`, every extension enforces writable buffer checks (`PyBUF_WRITABLE`) on mutated `span` outputs, strict `dtype`/`itemsize` format checks, overlapping-buffer alias rejection, `OverflowError` bounds checks on narrow integers, always-checked overflow-safe `span()` slicing, TLS RAII cleanup on fault unwinds, and zero raw `alloc`/`free` pointers (`PA_E006`).
- **Standardized Origin & Benchmark Card**: Every sub-package `README.md` opens with an **Origin & Attribution** block followed by a reproducible 4-row **Benchmark vs. Original** table (Pure Python vs. single-call `<name>_pa` vs. `loop-template` batch vs. Pure Pa Standalone native binary, reporting runtime, wall-clock median, speedup, and isolated Peak RSS).

## Repository Layout

```text
libpa/
├── .github/workflows/
│   └── release.yml                # Tag-triggered cibuildwheel + PyPI Trusted Publishing
├── packages/
│   ├── levenshtein-pa/            # `pip install levenshtein-pa` -> `import levenshtein_pa`
│   │   ├── pa/                    # Pure .pa kernels (zero Python dependency)
│   │   ├── binding/               # Thin @export boundary + input validation
│   │   ├── python/levenshtein_pa/ # 1:1 Python package (__init__.py + .pyi stubs)
│   │   ├── loop-template/         # Customizable zero-copy batch loop template
│   │   ├── tests/                 # Pure Pa standalone tests + Python differential tests
│   │   ├── setup.py               # Platform-tagged wheel builder via `pac build --shared`
│   │   └── pyproject.toml
│   ├── utm-pa/                    # `pip install utm-pa` -> `import utm_pa`
│   ├── kdtree-pa/                 # `pip install kdtree-pa` -> `import kdtree_pa`
│   ├── bm25-pa/                   # `pip install bm25-pa` -> `import bm25_pa`
│   ├── dtw-pa/                    # `pip install dtw-pa` -> `import dtw_pa` (zero-setup.py PEP 517)
│   ├── ahocorasick-pa/            # `pip install ahocorasick-pa` -> `import ahocorasick_pa`
│   ├── fft-pa/                    # `pip install fft-pa` -> `import fft_pa`
│   ├── bloom-pa/                  # `pip install bloom-pa` -> `import bloom_pa`
│   ├── geohash-pa/                # `pip install geohash-pa` -> `import geohash_pa`
│   ├── hnsw-pa/                   # `pip install hnsw-pa` -> `import hnsw_pa` (flagship HNSW ANN index)
│   ├── dijkstra-pa/               # `pip install dijkstra-pa` -> `import dijkstra_pa` (flagship CSR Dijkstra/A*)
│   └── pa-rag/                    # Zero-libc standalone `pa-ragd` (42 KB) + `pa-search` (58 KB) + Agent Skill
├── tools/
│   ├── build.py                   # Check, build, test, and wheel one or all packages
│   └── scaffold.py                # One-command <name>-pa package scaffolder (setuptools or pa_lang.pep517)
├── skills/
│   └── libpa-pkg/SKILL.md         # Reusable AI agent skill for scaffolding & verifying new packages
└── benchmarks/
    ├── _common.py                 # Shared isolated 4-way benchmark & Peak RSS harness
    ├── bench_levenshtein.py       # Isolated 4-way wall-clock & Peak RSS benchmarks
    ├── bench_utm.py
    ├── bench_kdtree.py
    ├── bench_bm25.py
    ├── bench_dtw.py
    ├── bench_ahocorasick.py
    ├── bench_fft.py
    ├── bench_bloom.py
    ├── bench_geohash.py
    ├── bench_hnsw.py
    └── bench_dijkstra.py
```

## Quickstart

### 1. Build & Test All Packages Locally

```bash
python tools/build.py build
python tools/build.py test
python tools/build.py wheel levenshtein-pa
```

### 2. Use from Python (Zero `ctypes` Boilerplate)

```bash
pip install levenshtein-pa
```

```python
import levenshtein_pa

dist = levenshtein_pa.levenshtein("kitten", "sitting")            # 3
h = levenshtein_pa.fnv1a_64("hello world")                        # 64-bit FNV-1a hash
dists = levenshtein_pa.levenshtein_batch("kitten", ["sitting", "mitten", "kitchen"])
```

### 3. Static Import in Pure Pa (Zero Python Dependency)

After `pip install levenshtein-pa` (auto-discovered via `pa_lang.libs`) or with `-I packages/levenshtein-pa/pa`:

```python
from levenshtein import levenshtein_bytes, fnv1a_64_bytes
```

```bash
pac build --mode prod main.pa -o app
```

### 4. Customize a High-Frequency Batch Loop (`loop-template/`)

```bash
cd packages/levenshtein-pa/loop-template
# Edit the marked loop body in custom_batch.pa, then compile:
pac build --shared --mode prod -I ../pa custom_batch.pa -o custom_batch.so
```

See [packages/levenshtein-pa/loop-template/README.md](packages/levenshtein-pa/loop-template/README.md) for details.
