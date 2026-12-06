#!/usr/bin/env python3
"""Isolated 4-way benchmark for levenshtein-pa."""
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

N_CANDIDATES = 10_000
MAX_DIST = 4
TRIALS = 3

WORKER_CODE = r'''
import array, json, time

mode, py_root, loop_dir, n_cand, max_dist = (
    sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
)

query = "algorithmic_optimization_pipeline_v2"
corpus_list = [
    f"algorithmic_optimisation_pipeline_v{i % 9}" if i % 10 == 0
    else f"unrelated_record_payload_entry_{i:06d}_suffix_data"
    for i in range(n_cand)
]


def py_levenshtein(a: str, b: str) -> int:
    ab = a.encode("utf-8")
    bb = b.encode("utf-8")
    n, m = len(ab), len(bb)
    prev = list(range(m + 1))
    curr = [0] * (m + 1)
    for i in range(1, n + 1):
        curr[0] = i
        ai = ab[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ai == bb[j - 1] else 1
            d = prev[j] + 1
            ins = curr[j - 1] + 1
            sub = prev[j - 1] + cost
            best = d if d < ins else ins
            curr[j] = sub if sub < best else best
        prev, curr = curr, prev
    return prev[m]


if mode == "python":
    t0 = time.perf_counter()
    hits = [(idx, d) for idx, s in enumerate(corpus_list) if (d := py_levenshtein(query, s)) <= max_dist]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
elif mode == "single":
    sys.path.insert(0, py_root)
    from levenshtein_pa import levenshtein
    t0 = time.perf_counter()
    hits = [(idx, d) for idx, s in enumerate(corpus_list) if (d := levenshtein(query, s)) <= max_dist]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
elif mode == "loop_template":
    sys.path.insert(0, loop_dir)
    import custom_batch
    q_bytes = query.encode("utf-8")
    chunks = [s.encode("utf-8") for s in corpus_list]
    corpus_bytes = b"".join(chunks)
    offsets = array.array("q", [0])
    pos = 0
    for b in chunks:
        pos += len(b)
        offsets.append(pos)
    out_idx = array.array("q", [0] * n_cand)
    out_dist = array.array("q", [0] * n_cand)
    t0 = time.perf_counter()
    n_hits = custom_batch.filter_batch(q_bytes, corpus_bytes, offsets, max_dist, out_idx, out_dist)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    hits = [(out_idx[i], out_dist[i]) for i in range(n_hits)]
else:
    raise SystemExit(f"unknown mode: {mode}")

print(json.dumps({"ms": elapsed_ms, "rss_mb": peak_rss_mb(), "hits": len(hits), "sample": hits[:5]}))
'''

PURE_PA_BENCH = f'''from levenshtein import levenshtein_str


def _cand_for(i) -> str_view:
    if i % 10 != 0:
        return "unrelated_record_payload_entry_000001_suffix_data"
    r = i % 9
    if r == 0:
        return "algorithmic_optimisation_pipeline_v0"
    if r == 1:
        return "algorithmic_optimisation_pipeline_v1"
    if r == 2:
        return "algorithmic_optimisation_pipeline_v2"
    if r == 3:
        return "algorithmic_optimisation_pipeline_v3"
    return "algorithmic_optimisation_pipeline_v4"


def _run_filter(query, n, max_dist) -> int:
    qlen = len(query)
    hits = 0
    for i in range(n):
        cand = _cand_for(i)
        diff = qlen - len(cand)
        if diff < 0:
            diff = -diff
        if diff > max_dist:
            continue
        if levenshtein_str(query, cand) <= max_dist:
            hits += 1
    return hits


def main() -> int:
    print(_run_filter(query="algorithmic_optimization_pipeline_v2", n={N_CANDIDATES}, max_dist={MAX_DIST}))
    return 0
'''


def main() -> None:
    pac = find_pac()
    pkg_dir, py_root = ensure_native_built("levenshtein-pa")
    with tempfile.TemporaryDirectory() as tmp:
        _, pure_bin = compile_bench_targets(pac, pkg_dir, PURE_PA_BENCH, Path(tmp))
        py_ms, py_rss, py_rec = run_py_worker(WORKER_CODE, ["python", str(py_root), tmp, str(N_CANDIDATES), str(MAX_DIST)], TRIALS)
        sg_ms, sg_rss, sg_rec = run_py_worker(WORKER_CODE, ["single", str(py_root), tmp, str(N_CANDIDATES), str(MAX_DIST)], TRIALS)
        lt_ms, lt_rss, lt_rec = run_py_worker(WORKER_CODE, ["loop_template", str(py_root), tmp, str(N_CANDIDATES), str(MAX_DIST)], TRIALS)
        pa_ms, pa_rss, pa_out = run_pure_pa_binary(pure_bin, TRIALS)

    assert py_rec["hits"] == sg_rec["hits"] == lt_rec["hits"] == int(pa_out)
    assert py_rec["sample"] == sg_rec["sample"] == lt_rec["sample"]
    print_4way_table(
        f"Fuzzy filter (dist <= {MAX_DIST}) over {N_CANDIDATES:,} strings (~40B each, {py_rec['hits']:,} matches)",
        TRIALS,
        [
            ("Pure Python (`for` loop)", "CPython", py_ms, py_rss),
            ("`levenshtein-pa` single-call (`levenshtein_pa.levenshtein`)", "CPython + `.so`", sg_ms, sg_rss),
            ("`loop-template` batch (`custom_batch.filter_batch`)", "CPython + `.so`", lt_ms, lt_rss),
            ("Pure Pa Standalone (`pac build --mode prod`)", "Native (No Python)", pa_ms, pa_rss),
        ],
    )


if __name__ == "__main__":
    main()
