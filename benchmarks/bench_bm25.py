#!/usr/bin/env python3
"""Isolated 4-way benchmark for bm25-pa."""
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

N_DOCS = 20_000
DOC_LEN = 40
TOP_K = 10
TRIALS = 3

WORKER_CODE = r'''
import array, heapq, json, time

mode, py_root, loop_dir, n_docs, doc_len, top_k = (
    sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
)

tokens = array.array("Q", [0] * (n_docs * doc_len))
offsets = array.array("q", [0] * (n_docs + 1))
boosts = array.array("d", [0.0] * n_docs)
pos = 0
for d in range(n_docs):
    offsets[d] = pos
    boosts[d] = 1.0 + float(d % 7) * 0.1
    for j in range(doc_len):
        tok = (d * 31 + j * 17) % 1000 + 1
        if d % 50 == 0 and j < 4:
            tok = j + 1
        tokens[pos] = tok
        pos += 1
offsets[n_docs] = pos

q_terms = array.array("Q", [1, 2, 3, 4, 5])
q_idfs = array.array("d", [3.2, 2.8, 3.5, 4.1, 2.5])
avgdl, k1, b, min_score = float(doc_len), 1.5, 0.75, 0.01

if mode == "python":
    q_map = {t: j for j, t in enumerate(q_terms)}
    qi_list = list(q_idfs)
    qlen = len(qi_list)
    t0 = time.perf_counter()
    scored = []
    for d in range(n_docs):
        s, e = offsets[d], offsets[d + 1]
        norm = k1 * (1.0 - b + b * (e - s) / avgdl)
        tfs = [0] * qlen
        for idx_t in range(s, e):
            j = q_map.get(tokens[idx_t])
            if j is not None:
                tfs[j] += 1
        sc = 0.0
        for j in range(qlen):
            tf = tfs[j]
            if tf > 0:
                sc += qi_list[j] * (tf * (k1 + 1.0)) / (tf + norm)
        boosted = sc * boosts[d]
        if boosted >= min_score:
            scored.append((boosted, -d, d))
    top = heapq.nlargest(top_k, scored)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    result = [(d, round(sc, 6)) for sc, _, d in top]
elif mode == "single":
    sys.path.insert(0, py_root)
    from bm25_pa import _native
    mv = memoryview(tokens)
    t0 = time.perf_counter()
    scored = []
    for d in range(n_docs):
        s, e = offsets[d], offsets[d + 1]
        sc = _native.bm25_score_doc_export(mv[s:e], q_terms, q_idfs, avgdl, k1, b)
        boosted = sc * boosts[d]
        if boosted >= min_score:
            scored.append((boosted, -d, d))
    top = heapq.nlargest(top_k, scored)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    result = [(d, round(sc, 6)) for sc, _, d in top]
elif mode == "loop_template":
    sys.path.insert(0, loop_dir)
    import custom_batch
    out_i, out_s = array.array("q", [0] * top_k), array.array("d", [0.0] * top_k)
    t0 = time.perf_counter()
    cnt = custom_batch.boosted_topk_batch(
        tokens, offsets, boosts, q_terms, q_idfs, avgdl, k1, b, min_score, top_k, out_i, out_s
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    result = [(out_i[i], round(out_s[i], 6)) for i in range(cnt)]
else:
    raise SystemExit(f"unknown mode: {mode}")

print(json.dumps({"ms": elapsed_ms, "rss_mb": peak_rss_mb(), "top": result}))
'''

PURE_PA_BENCH = f'''from bm25 import bm25_score_doc, topk_push, topk_sort_desc


def _build_corpus(tokens, offsets, boosts, n_docs, doc_len) -> void:
    pos = 0
    for d in range(n_docs):
        offsets[d] = pos
        boosts[d] = 1.0 + float(d % 7) * 0.1
        for j in range(doc_len):
            tok = (d * 31 + j * 17) % 1000 + 1
            if d % 50 == 0 and j < 4:
                tok = j + 1
            tokens[pos] = uint(tok)
            pos += 1
    offsets[n_docs] = pos


def main() -> int:
    n_docs = {N_DOCS}
    doc_len = {DOC_LEN}
    top_k = {TOP_K}
    tokens = [uint(0)] * (n_docs * doc_len)
    offsets = [0] * (n_docs + 1)
    boosts = [0.0] * n_docs
    _build_corpus(tokens=mut(tokens), offsets=mut(offsets), boosts=mut(boosts), n_docs=n_docs, doc_len=doc_len)

    q_terms = [uint(1), uint(2), uint(3), uint(4), uint(5)]
    q_idfs = [3.2, 2.8, 3.5, 4.1, 2.5]
    out_i = [0] * top_k
    out_s = [0.0] * top_k
    cnt = 0
    for d in range(n_docs):
        s = offsets[d]
        e = offsets[d + 1]
        doc = span(tokens, s, e - s)
        raw = bm25_score_doc(doc_tokens=doc, q_terms=q_terms, q_idfs=q_idfs, avgdl=float(doc_len), k1=1.5, b=0.75)
        boosted = raw * boosts[d]
        if boosted >= 0.01:
            cnt = topk_push(out_idx=mut(out_i), out_scores=mut(out_s), count=cnt, k=top_k, doc_idx=d, score=boosted)
    topk_sort_desc(out_idx=mut(out_i), out_scores=mut(out_s), count=cnt)
    print(out_i[0])
    return 0
'''


def main() -> None:
    pac = find_pac()
    pkg_dir, py_root = ensure_native_built("bm25-pa")
    with tempfile.TemporaryDirectory() as tmp:
        _, pure_bin = compile_bench_targets(pac, pkg_dir, PURE_PA_BENCH, Path(tmp))
        args_base = [str(py_root), tmp, str(N_DOCS), str(DOC_LEN), str(TOP_K)]
        py_ms, py_rss, py_rec = run_py_worker(WORKER_CODE, ["python", *args_base], TRIALS)
        sg_ms, sg_rss, sg_rec = run_py_worker(WORKER_CODE, ["single", *args_base], TRIALS)
        lt_ms, lt_rss, lt_rec = run_py_worker(WORKER_CODE, ["loop_template", *args_base], TRIALS)
        pa_ms, pa_rss, pa_out = run_pure_pa_binary(pure_bin, TRIALS)

    assert py_rec["top"] == sg_rec["top"] == lt_rec["top"]
    assert int(pa_out) == py_rec["top"][0][0]
    print_4way_table(
        f"Boosted Okapi BM25 top-{TOP_K} ranking over {N_DOCS:,} CSR docs ({N_DOCS * DOC_LEN:,} tokens, 5-term query)",
        TRIALS,
        [
            ("Pure Python (`for` loop + `heapq`)", "CPython", py_ms, py_rss),
            ("`bm25-pa` single-call (`bm25_score_doc`)", "CPython + `.so`", sg_ms, sg_rss),
            ("`loop-template` batch (`custom_batch.boosted_topk_batch`)", "CPython + `.so`", lt_ms, lt_rss),
            ("Pure Pa Standalone (`pac build --mode prod`)", "Native (No Python)", pa_ms, pa_rss),
        ],
    )


if __name__ == "__main__":
    main()
