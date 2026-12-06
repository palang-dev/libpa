# bloom-pa

Fast, zero-dependency probabilistic data structure suite — **Bloom Filter**, **HyperLogLog**, and **Count-Min Sketch** over flat zero-copy buffers — compiled from pure [Pa](https://github.com/palang-dev/pa) via LLVM into a tiny `cp311-abi3` native wheel (plus `cp310`).

## Install

```bash
pip install bloom-pa
```

## Quick Start (Python)

```python
import bloom_pa as bp

bf = bp.BloomFilter.from_capacity(capacity=10_000, false_positive_rate=0.01)
bf.add_batch([b"alice", b"bob", b"carol"])
assert b"alice" in bf

hll = bp.HyperLogLog(precision=12)
hll.add_batch([f"user-{i % 5000}" for i in range(15_000)])
est_unique = hll.count()

cms = bp.CountMinSketch(width=1024, depth=5)
cms.add(b"hot-key", count=42)
assert cms.estimate(b"hot-key") >= 42
```

## Pure Pa Import

`bloom-pa` exposes its pure Pa sketches via the `pa_lang.libs` entry point (`from bloom import bloom_add, bloom_contains, bloom_stats, hll_add, hll_count, cms_add, cms_estimate`) with zero Python runtime dependency.

## Benchmark (Isolated 4-Way, Linux x86_64)

Workload: Bloom filter streaming dedup (`40,000` keys, `524,288` bits, `k=7`), 3-run median, 100% exact parity (`novel_keys=25000`).

| Implementation | Runtime | Median Time | Speedup | Peak RSS |
|---|---|---:|---:|---:|
| Pure Python (double-hash Bloom) | CPython | 406.57 ms | 1.0x | 17.6 MB |
| Python + `bloom-pa` (per-key loop) | CPython + Pa | 63.71 ms | 6.4x | 17.9 MB |
| Python + `bloom-pa` (`loop-template` batch) | CPython + Pa | 5.39 ms | 75.5x | 18.1 MB |
| Pure Pa binary (`from bloom import ...`) | Native (no Python) | 4.98 ms | 81.6x | 2.2 MB |

Reproduce: `python benchmarks/bench_bloom.py`
