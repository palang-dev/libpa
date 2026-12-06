# geohash-pa

Fast, zero-dependency WGS84 Base32 Geohash encoder, decoder, 8-neighbor lookup (with antimeridian wraparound), and zero-copy batch operations — compiled from pure [Pa](https://github.com/palang-dev/pa) via LLVM into a tiny `cp311-abi3` native wheel (plus `cp310`).

## Install

```bash
pip install geohash-pa
```

## Quick Start (Python)

```python
import geohash_pa as gh

code = gh.encode(35.681236, 139.767125, precision=7)  # "xn76urx"
box = gh.decode(code)                                 # GeohashBox(lat=..., lon=..., lat_err=..., lon_err=...)
nbrs = gh.neighbors(code)                             # {'n': ..., 'ne': ..., ..., 'nw': ...}
codes = gh.encode_batch([35.6812, 37.7749], [139.7671, -122.4194], precision=7)
```

## Pure Pa Import

`geohash-pa` exposes its pure Pa implementation via the `pa_lang.libs` entry point (`from geohash import geohash_encode, geohash_decode, geohash_neighbor, geohash_encode_batch, geohash_decode_batch`) with zero Python runtime dependency.

## Benchmark (Isolated 4-Way, Linux x86_64)

Workload: WGS84 Base32 Geohash encode (`50,000` coordinates → precision `9`), 3-run median, 100% exact parity (`byte_checksum=41423289`).

| Implementation | Runtime | Median Time | Speedup | Peak RSS |
|---|---|---:|---:|---:|
| Pure Python (Base32 geohash) | CPython | 347.06 ms | 1.0x | 18.3 MB |
| Python + `geohash-pa` (per-coord loop) | CPython + Pa | 109.81 ms | 3.2x | 18.2 MB |
| Python + `geohash-pa` (`encode_batch_bytes`) | CPython + Pa | 20.44 ms | 17.0x | 18.4 MB |
| Pure Pa binary (`from geohash import ...`) | Native (no Python) | 22.26 ms | 15.6x | 2.9 MB |

Reproduce: `python benchmarks/bench_geohash.py`
