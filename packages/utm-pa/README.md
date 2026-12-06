# `utm-pa`

[![PyPI version](https://img.shields.io/pypi/v/utm-pa?style=flat-square&color=C4B5FD&labelColor=111113)](https://pypi.org/project/utm-pa/)
[![Python 3.10-3.14](https://img.shields.io/pypi/pyversions/utm-pa?style=flat-square&color=52525B&labelColor=111113)](https://pypi.org/project/utm-pa/)
[![License: MIT](https://img.shields.io/badge/license-MIT-52525B?style=flat-square&labelColor=111113)](https://github.com/palang-dev/libpa/blob/main/LICENSE)
[![Docs](https://img.shields.io/badge/docs-palang.dev%2Flibpa-C4B5FD?style=flat-square&labelColor=111113)](https://palang.dev/libpa.html)

Fast, pre-compiled LLVM native **WGS84 Transverse Mercator (lat/lon &harr; UTM)** coordinate projection with zero-copy batch arrays (up to **20.7&times;** faster than pure Python, **2.3 MB** standalone Peak RSS) for Python 3.10–3.14+ and [Pa](https://palang.dev/)—zero compiler setup, zero `ctypes` boilerplate, `.pyi` type stubs included.

> **Origin & Attribution**
> - **Algorithm**: Standard WGS84 Transverse Mercator series from USGS Bulletin 1532 (*Map Projections — A Working Manual*, Snyder 1987), including standard Norway (`32V`) and Svalbard (`31X`/`33X`/`35X`/`37X`) UTM zone exceptions.
> - **Implementation**: 100% clean-room implementation from scratch in pure **Pa** (`.pa`) — zero C/C++ boilerplate, zero garbage collection, deterministic stack/RAII memory layout, compiled via LLVM `-O2`.
> - **License**: MIT

## Benchmark vs. Original

**Workload**: Project **100,000 WGS84 GPS coordinates** into UTM Zone 54N and filter points within **10 km** of Tokyo Station (`10,000` matches), verified for 100% identical `(index, distance)` output across all four runs.  
**Environment**: Linux x86-64 · CPython 3.12 · `pac 0.1.3 --mode prod` · isolated subprocess per mode, 3-run median (`time.perf_counter` + `resource.getrusage` Peak RSS).

| Implementation | Runtime | Median Time | Speedup | Peak RSS |
|---|---|---:|---:|---:|
| Pure Python (`for` loop) | CPython | 183.08 ms | 1.0x | 19.4 MB |
| `utm-pa` single-call (`utm_pa.from_latlon`) | CPython + `.so` | 155.61 ms | **1.2x** | 20.2 MB |
| `loop-template` batch (`custom_batch.filter_geofence_batch`) | CPython + `.so` | **8.84 ms** | **20.7x** | 21.1 MB |
| Pure Pa Standalone (`pac build --mode prod`) | Native (No Python) | **11.10 ms** | **16.5x** | **2.3 MB** |

> *Note: Single-call `utm_pa.from_latlon` crosses the Python/C boundary 100,000 times for ~20 floating-point ops where CPython's `math` module already runs in C; batch projection (`from_latlon_batch` / `loop-template`) eliminates the Python loop entirely for a **20.7&times;** speedup. CPython rows include the ~19 MB interpreter baseline; Pure Pa Standalone includes full OS process startup and drops Peak RSS to **2.3 MB**.*

Reproduce locally:

```bash
python benchmarks/bench_utm.py
```

---

## Quick Usage

### 1. Python (Pre-compiled `.so` / `.pyd`, Zero `ctypes`)

```bash
pip install utm-pa
```

```python
import utm_pa

e, n, zone, letter = utm_pa.from_latlon(35.6812, 139.7671)   # Zone 54S
lat, lon = utm_pa.to_latlon(e, n, zone, zone_letter=letter)  # (35.6812, 139.7671)

# Zero-copy batch projection over array.array / NumPy buffers
es, ns, zs, norths = utm_pa.from_latlon_batch([35.6812, -33.8688], [139.7671, 151.2093])
lats, lons = utm_pa.to_latlon_batch(es, ns, zs, norths)
```

### 2. Pure Pa Standalone (Zero Python Runtime)

After `pip install utm-pa` (via the `pa_lang.libs` entry point) or with `-I packages/utm-pa/pa`:

```python
from utm import from_latlon_point, to_latlon_point
```

```bash
pac build --mode prod main.pa -o app
```

### 3. Custom Batch Loop (`loop-template/`)

To fuse UTM projection with custom geofence or distance logic in native code, edit only the marked loop body in [`loop-template/custom_batch.pa`](./loop-template/custom_batch.pa) and compile directly to an importable `.so`:

```bash
cd packages/utm-pa/loop-template
pac build --shared --mode prod -I ../pa custom_batch.pa -o custom_batch.so
```
