"""dtw_pa — Native LLVM-compiled 1D Dynamic Time Warping (DTW) & LB_Keogh kernels."""
from __future__ import annotations

import array
from collections.abc import Sequence
from pathlib import Path

from . import _native

__all__ = [
    "dtw_distance",
    "lb_keogh_envelope",
    "lb_keogh",
    "dtw_batch",
    "dtw_nearest",
]


def _pa_libs_dir() -> str:
    """Entry point for `pa_lang.libs` static imports (`from dtw import ...`)."""
    bundled = Path(__file__).resolve().parent / "_pa"
    if bundled.is_dir():
        return str(bundled)
    return str(Path(__file__).resolve().parents[2] / "pa")


def _as_f64(data: Sequence[float] | array.array | memoryview) -> array.array | memoryview:
    if isinstance(data, array.array) and data.typecode == "d":
        return data
    if isinstance(data, memoryview) and data.format == "d" and data.c_contiguous:
        return data
    return array.array("d", (float(x) for x in data))


def _pack_csr(series_list: Sequence[Sequence[float]]) -> tuple[array.array, array.array]:
    corpus = array.array("d")
    offsets = array.array("q", [0])
    for seq in series_list:
        corpus.extend(float(x) for x in seq)
        offsets.append(len(corpus))
    return corpus, offsets


def dtw_distance(
    a: Sequence[float] | array.array | memoryview,
    b: Sequence[float] | array.array | memoryview,
    *,
    window: int = -1,
) -> float:
    """Compute 1D Euclidean DTW distance between `a` and `b` (optional Sakoe-Chiba `window`)."""
    ba = _as_f64(a)
    bb = _as_f64(b)
    d = _native.dtw_distance_export(ba, bb, int(window))
    if d < 0.0:
        raise ValueError("a and b must be non-empty finite float sequences")
    return d


def lb_keogh_envelope(
    query: Sequence[float] | array.array | memoryview,
    window: int,
) -> tuple[array.array, array.array]:
    """Compute `(upper, lower)` Sakoe-Chiba LB_Keogh envelopes for `query`."""
    bq = _as_f64(query)
    n = len(bq)
    up = array.array("d", [0.0]) * n
    lo = array.array("d", [0.0]) * n
    rc = _native.lb_keogh_envelope_export(bq, int(window), up, lo)
    if rc < 0:
        raise ValueError("query must be non-empty finite floats and window >= 0")
    return up, lo


def lb_keogh(
    candidate: Sequence[float] | array.array | memoryview,
    upper: Sequence[float] | array.array | memoryview,
    lower: Sequence[float] | array.array | memoryview,
) -> float:
    """Compute O(n) LB_Keogh lower bound against precomputed `(upper, lower)` envelopes."""
    d = _native.lb_keogh_export(_as_f64(candidate), _as_f64(upper), _as_f64(lower))
    if d < 0.0:
        raise ValueError("candidate, upper, and lower must be same-length non-empty finite sequences")
    return d


def dtw_batch(
    query: Sequence[float] | array.array | memoryview,
    candidates: Sequence[Sequence[float]],
    *,
    window: int = -1,
) -> list[float]:
    """Compute DTW distance from `query` to every series in `candidates` in one native call."""
    n = len(candidates)
    if n == 0:
        return []
    bq = _as_f64(query)
    corpus, offsets = _pack_csr(candidates)
    out = array.array("d", [0.0]) * n
    rc = _native.dtw_batch_export(bq, corpus, offsets, int(window), out)
    if rc < 0:
        raise ValueError("invalid query or candidate series in dtw_batch")
    return out.tolist()


def dtw_nearest(
    query: Sequence[float] | array.array | memoryview,
    candidates: Sequence[Sequence[float]],
    *,
    window: int = -1,
) -> tuple[int, float]:
    """Return `(best_index, dtw_dist)` using LB_Keogh pruning + early-abandoning DTW."""
    if len(candidates) == 0:
        raise ValueError("candidates must be non-empty")
    bq = _as_f64(query)
    corpus, offsets = _pack_csr(candidates)
    idx, dist, valid = _native.dtw_nearest_batch_export(bq, corpus, offsets, int(window))
    if not valid:
        raise ValueError("invalid query or candidate series in dtw_nearest")
    return (idx, dist)
