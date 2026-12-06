#!/usr/bin/env python3
"""Isolated 4-way benchmark for dtw-pa."""
from __future__ import annotations

import tempfile
from pathlib import Path

from _common import (
    compile_bench_targets,
    ensure_native_built,
    find_pac,
    print_4way_table,
    run_pure_pa_binary,
    run_py_worker,
)

N_SERIES = 600
SERIES_LEN = 64
WINDOW = 8
MAX_DIST = 2.5
TRIALS = 3

WORKER_CODE = r'''
import array, json, math, time

mode, py_root, loop_dir, n_series, slen, window, max_dist = (
    sys.argv[1], sys.argv[2], sys.argv[3],
    int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), float(sys.argv[7]),
)

query = array.array("d", [math.sin(float(j) * 0.25) for j in range(slen)])
corpus = array.array("d", [0.0] * (n_series * slen))
offsets = array.array("q", [0] * (n_series + 1))
for i in range(n_series):
    offsets[i] = i * slen
    phase = 0.05 * float(i % 20) if i % 15 == 0 else 1.8 + 0.1 * float(i % 9)
    amp = 1.0 if i % 15 == 0 else 2.0
    for j in range(slen):
        corpus[i * slen + j] = amp * math.sin(float(j) * 0.25 + phase)
offsets[n_series] = n_series * slen

def py_dtw_early(a, b, w, max_d2):
    n, m = len(a), len(b)
    inf = 1e308
    prev = [inf] * (m + 1)
    curr = [inf] * (m + 1)
    prev[0] = 0.0
    for i in range(1, n + 1):
        j_lo = max(1, i - w)
        j_hi = min(m, i + w)
        curr[j_lo - 1] = inf
        ai = a[i - 1]
        rmin = inf
        for j in range(j_lo, j_hi + 1):
            d = ai - b[j - 1]
            v = d * d + min(prev[j], curr[j - 1], prev[j - 1])
            curr[j] = v
            if v < rmin:
                rmin = v
        if rmin > max_d2:
            return inf
        if j_hi < m:
            curr[j_hi + 1] = inf
        for j in range(j_lo - 1, j_hi + 1):
            prev[j] = curr[j]
        prev[0] = inf
    return prev[m]

if mode == "python":
    q_list = list(query)
    upper = [max(q_list[max(0, i - window) : min(slen, i + window + 1)]) for i in range(slen)]
    lower = [min(q_list[max(0, i - window) : min(slen, i + window + 1)]) for i in range(slen)]
    max_d2 = max_dist * max_dist
    t0 = time.perf_counter()
    hits = 0
    acc = 0.0
    for i in range(n_series):
        s = offsets[i]
        cand = corpus[s : s + slen]
        lb = 0.0
        for j in range(slen):
            v = cand[j]
            if v > upper[j]:
                d = v - upper[j]
                lb += d * d
            elif v < lower[j]:
                d = lower[j] - v
                lb += d * d
        if lb > max_d2:
            continue
        sq = py_dtw_early(q_list, cand, window, max_d2)
        if sq <= max_d2:
            hits += 1
            acc += math.sqrt(sq)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    result = [hits, round(acc, 6)]
elif mode == "single":
    sys.path.insert(0, py_root)
    from dtw_pa import dtw_distance, lb_keogh, lb_keogh_envelope
    mv = memoryview(corpus)
    upper, lower = lb_keogh_envelope(query, window=window)
    t0 = time.perf_counter()
    hits = 0
    acc = 0.0
    for i in range(n_series):
        s = offsets[i]
        cand = mv[s : s + slen]
        if lb_keogh(cand, upper, lower) > max_dist:
            continue
        dist = dtw_distance(query, cand, window=window)
        if dist <= max_dist:
            hits += 1
            acc += dist
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    result = [hits, round(acc, 6)]
elif mode == "batch":
    sys.path.insert(0, loop_dir)
    import custom_batch
    out_idx = array.array("q", [0]) * n_series
    out_dst = array.array("d", [0.0]) * n_series
    t0 = time.perf_counter()
    hits = custom_batch.filter_similar_series(query, corpus, offsets, window, max_dist, out_idx, out_dst)
    acc = sum(out_dst[:hits])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    result = [int(hits), round(acc, 6)]

print(json.dumps({"ms": elapsed_ms, "rss_mb": peak_rss_mb(), "result": result}))
'''

PURE_PA_CODE = f'''
from dtw import dtw_sq_early, lb_keogh_envelope, lb_keogh_sq


def main() -> int:
    n_series = {N_SERIES}
    slen = {SERIES_LEN}
    window = {WINDOW}
    max_dist = {MAX_DIST}
    max_d2 = max_dist * max_dist

    query_buf = [0.0] * slen
    for j in range(slen):
        query_buf[j] = sin(float(j) * 0.25)
    query = span(query_buf, 0, slen)

    corpus_buf = [0.0] * (n_series * slen)
    offsets_buf = [0] * (n_series + 1)
    for i in range(n_series):
        offsets_buf[i] = i * slen
        phase = 0.05 * float(i % 20) if i % 15 == 0 else 1.8 + 0.1 * float(i % 9)
        amp = 1.0 if i % 15 == 0 else 2.0
        for j in range(slen):
            corpus_buf[i * slen + j] = amp * sin(float(j) * 0.25 + phase)
    offsets_buf[n_series] = n_series * slen
    corpus = span(corpus_buf, 0, n_series * slen)

    upper = [0.0] * slen
    lower = [0.0] * slen
    lb_keogh_envelope(query=query, window=window, out_upper=mut(upper), out_lower=mut(lower))
    upper_s = span(upper, 0, slen)
    lower_s = span(lower, 0, slen)
    hits = 0
    acc = 0.0
    for i in range(n_series):
        s = offsets_buf[i]
        cand = span(corpus, s, slen)
        if lb_keogh_sq(cand=cand, upper=upper_s, lower=lower_s) > max_d2:
            continue
        sq = dtw_sq_early(a=query, b=cand, window=window, max_cost2=max_d2)
        if sq <= max_d2:
            hits += 1
            acc = acc + sqrt(sq)
    print(hits)
    print(acc)
    return 0
'''


def main() -> int:
    pac = find_pac()
    pkg, py_root = ensure_native_built("dtw-pa")

    with tempfile.TemporaryDirectory() as tmp:
        loop_so, pure_bin = compile_bench_targets(pac, pkg, PURE_PA_CODE, Path(tmp))
        extra = [str(py_root), str(loop_so.parent), str(N_SERIES), str(SERIES_LEN), str(WINDOW), str(MAX_DIST)]
        py_ms, py_rss, py_rec = run_py_worker(WORKER_CODE, ["python", *extra], TRIALS)
        s_ms, s_rss, s_rec = run_py_worker(WORKER_CODE, ["single", *extra], TRIALS)
        b_ms, b_rss, b_rec = run_py_worker(WORKER_CODE, ["batch", *extra], TRIALS)
        pa_ms, pa_rss, pa_out = run_pure_pa_binary(pure_bin, TRIALS)

    lines = pa_out.splitlines()
    pa_res = [int(lines[0]), round(float(lines[1]), 6)]
    assert py_rec["result"] == s_rec["result"] == b_rec["result"] == pa_res, (
        f"Parity mismatch: py={py_rec['result']} single={s_rec['result']} batch={b_rec['result']} pa={pa_res}"
    )

    print_4way_table(
        f"DTW + LB_Keogh filter ({N_SERIES} series x len {SERIES_LEN}, window={WINDOW}, max_dist={MAX_DIST})",
        TRIALS,
        [
            ("Pure Python (LB_Keogh + early DTW)", "CPython", py_ms, py_rss),
            ("Python + `dtw-pa` (per-series loop)", "CPython + Pa", s_ms, s_rss),
            ("Python + `dtw-pa` (`loop-template` batch)", "CPython + Pa", b_ms, b_rss),
            ("Pure Pa binary (`from dtw import ...`)", "Native (no Python)", pa_ms, pa_rss),
        ],
    )
    print(f"\nParity verified: hits={pa_res[0]}, sum_dist={pa_res[1]} (exact match across all 4 modes).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
