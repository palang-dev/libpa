# dtw-pa

Fast, zero-dependency 1D Dynamic Time Warping (DTW) with Sakoe–Chiba band, LB_Keogh lower-bound pruning, early abandoning, and zero-copy CSR batch search — compiled from pure [Pa](https://github.com/palang-dev/pa) via LLVM into a tiny `cp311-abi3` native wheel (plus `cp310`).

## Install

```bash
pip install dtw-pa
```

## Quick Start (Python)

```python
from array import array
import dtw_pa as dtw

dist = dtw.dtw_distance([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 2.0, 3.0, 4.0], window=2)
upper, lower = dtw.lb_keogh_envelope([1.0, 2.0, 3.0, 4.0], window=1)
lb = dtw.lb_keogh([2.0, 3.0, 4.0, 5.0], upper, lower)

# Zero-copy nearest-series search over a CSR corpus
corpus = array("d", [10.0, 10.0, 10.0, 10.0, 1.0, 2.1, 3.0, 4.0])
offsets = array("q", [0, 4, 8])
hit = dtw.dtw_nearest_batch(array("d", [1.0, 2.0, 3.0, 4.0]), corpus, offsets, window=1)
```

## Pure Pa Import

`dtw-pa` exposes its pure Pa implementation via the `pa_lang.libs` entry point (`from dtw import dtw_distance, dtw_sq_early, lb_keogh_envelope, lb_keogh_sq, dtw_nearest_batch`) with zero Python runtime dependency.

## Benchmark (Isolated 4-Way, Linux x86_64)

Workload: DTW + LB_Keogh filter (`600` series × length `64`, `window=8`, `max_dist=2.5`), 3-run median, 100% exact parity (`hits=40`, `sum_dist=22.97761`).

| Implementation | Runtime | Median Time | Speedup | Peak RSS |
|---|---|---:|---:|---:|
| Pure Python (LB_Keogh + early DTW) | CPython | 24.10 ms | 1.0x | 17.6 MB |
| Python + `dtw-pa` (per-series loop) | CPython + Pa | 1.14 ms | 21.1x | 17.6 MB |
| Python + `dtw-pa` (`loop-template` batch) | CPython + Pa | 0.29 ms | 84.0x | 17.6 MB |
| Pure Pa binary (`from dtw import ...`) | Native (no Python) | 3.76 ms | 6.4x | 2.7 MB |

Reproduce: `python benchmarks/bench_dtw.py`
