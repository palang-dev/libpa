# ahocorasick-pa

Fast, zero-dependency flat-array Aho–Corasick multi-pattern DFA matcher — compiled from pure [Pa](https://github.com/palang-dev/pa) via LLVM into a tiny `cp311-abi3` native wheel (plus `cp310`).

## Install

```bash
pip install ahocorasick-pa
```

## Quick Start (Python)

```python
import ahocorasick_pa as ac

auto = ac.Automaton([b"he", b"she", b"his", b"hers"])
auto.count(b"ushers")        # 3
auto.find_first(b"ushers")   # Match(start=1, end=4, pattern_id=1)
auto.find_all(b"ushers")     # [Match(1, 4, 1), Match(2, 4, 0), Match(2, 6, 3)]
auto.count_batch([b"ushers", b"xyz", b"his hers"])  # [3, 0, 3]
```

## Pure Pa Import

`ahocorasick-pa` exposes its pure Pa DFA engine via the `pa_lang.libs` entry point (`from ahocorasick import ac_build, ac_count, ac_find_first, ac_find_all, ac_count_batch`) with zero Python runtime dependency.

## Benchmark (Isolated 4-Way, Linux x86_64)

Workload: Aho–Corasick multi-pattern scan (`8,000` docs × `128 B` = `1000 KB`, `16` patterns), 3-run median, 100% exact parity (`matched_docs=6000`, `total_hits=86000`).

| Implementation | Runtime | Median Time | Speedup | Peak RSS |
|---|---|---:|---:|---:|
| Pure Python (Aho-Corasick DFA) | CPython | 135.94 ms | 1.0x | 17.7 MB |
| Python + `ahocorasick-pa` (per-doc loop) | CPython + Pa | 13.49 ms | 10.1x | 18.4 MB |
| Python + `ahocorasick-pa` (`loop-template` batch) | CPython + Pa | 2.79 ms | 48.7x | 18.5 MB |
| Pure Pa binary (`from ahocorasick import ...`) | Native (no Python) | 6.60 ms | 20.6x | 2.9 MB |

Reproduce: `python benchmarks/bench_ahocorasick.py`
