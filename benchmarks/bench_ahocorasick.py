#!/usr/bin/env python3
"""Isolated 4-way benchmark for ahocorasick-pa."""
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

N_DOCS = 8_000
DOC_LEN = 128
MIN_HITS = 2
TRIALS = 3

WORKER_CODE = r'''
import array, json, time

mode, py_root, loop_dir, n_docs, doc_len, min_hits = (
    sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
)

patterns = [
    b"error", b"warning", b"timeout", b"latency", b"critical",
    b"packet", b"retry", b"overflow", b"socket", b"denied",
    b"corrupt", b"expired", b"throttle", b"deadlock", b"panic",
    b"invalid",
]
base_chunks = [
    b"info: ok status=200 path=/health ",
    b"error: socket timeout on retry! ",
    b"warning: latency throttle active ",
    b"critical: deadlock panic overflow ",
]
corpus = bytearray()
offsets = array.array("q", [0])
for d in range(n_docs):
    chunk = base_chunks[d % 4]
    doc = (chunk * ((doc_len // len(chunk)) + 1))[:doc_len]
    corpus.extend(doc)
    offsets.append(len(corpus))

if mode == "python":
    # Reference pure-Python Aho-Corasick DFA (same algorithm)
    from collections import deque
    trie = [[-1] * 256]
    out_cnt = [0]
    for p in patterns:
        cur = 0
        for b in p:
            nxt = trie[cur][b]
            if nxt == -1:
                nxt = len(trie)
                trie[cur][b] = nxt
                trie.append([-1] * 256)
                out_cnt.append(0)
            cur = nxt
        out_cnt[cur] += 1
    fail = [0] * len(trie)
    q = deque()
    for c in range(256):
        if trie[0][c] != -1:
            q.append(trie[0][c])
        else:
            trie[0][c] = 0
    while q:
        u = q.popleft()
        fu = fail[u]
        out_cnt[u] += out_cnt[fu]
        tu, tf = trie[u], trie[fu]
        for c in range(256):
            v = tu[c]
            if v != -1:
                fail[v] = tf[c]
                q.append(v)
            else:
                tu[c] = tf[c]
    t0 = time.perf_counter()
    matched_docs = 0
    total_hits = 0
    for d in range(n_docs):
        s, e = offsets[d], offsets[d + 1]
        st = 0
        cnt = 0
        for b in corpus[s:e]:
            st = trie[st][b]
            cnt += out_cnt[st]
        if cnt >= min_hits:
            matched_docs += 1
            total_hits += cnt
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    result = [matched_docs, total_hits]
elif mode == "single":
    sys.path.insert(0, py_root)
    import ahocorasick_pa as ac
    auto = ac.Automaton(patterns)
    mv = memoryview(corpus)
    t0 = time.perf_counter()
    matched_docs = 0
    total_hits = 0
    for d in range(n_docs):
        s, e = offsets[d], offsets[d + 1]
        cnt = auto.count(mv[s:e])
        if cnt >= min_hits:
            matched_docs += 1
            total_hits += cnt
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    result = [matched_docs, total_hits]
elif mode == "batch":
    sys.path.insert(0, py_root)
    sys.path.insert(0, loop_dir)
    import ahocorasick_pa as ac
    import custom_batch
    auto = ac.Automaton(patterns)
    out_idx = array.array("q", [0]) * n_docs
    out_cnt = array.array("q", [0]) * n_docs
    t0 = time.perf_counter()
    matched_docs = custom_batch.filter_matching_docs(
        corpus, offsets, auto._next_table, auto._out_count, auto.n_states, min_hits, out_idx, out_cnt
    )
    total_hits = sum(out_cnt[:matched_docs])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    result = [int(matched_docs), int(total_hits)]

print(json.dumps({"ms": elapsed_ms, "rss_mb": peak_rss_mb(), "result": result}))
'''

PAT_STRS = [
    b"error", b"warning", b"timeout", b"latency", b"critical",
    b"packet", b"retry", b"overflow", b"socket", b"denied",
    b"corrupt", b"expired", b"throttle", b"deadlock", b"panic",
    b"invalid",
]
PAT_BYTES_JOINED = b"".join(PAT_STRS)
PAT_OFFSETS = [0]
for _p in PAT_STRS:
    PAT_OFFSETS.append(PAT_OFFSETS[-1] + len(_p))

CHUNKS = [
    b"info: ok status=200 path=/health ",
    b"error: socket timeout on retry! ",
    b"warning: latency throttle active ",
    b"critical: deadlock panic overflow ",
]
CHUNK_DOCS = [((c * ((DOC_LEN // len(c)) + 1))[:DOC_LEN]) for c in CHUNKS]
CHUNKS_FLAT = b"".join(CHUNK_DOCS)

PURE_PA_CODE = f'''
from ahocorasick import ac_build, ac_count


def main() -> int:
    pats_raw = [{", ".join(f"u8({b})" for b in PAT_BYTES_JOINED)}]
    offs_raw = [{", ".join(str(x) for x in PAT_OFFSETS)}]
    n_pats = {len(PAT_STRS)}
    total_pat = {len(PAT_BYTES_JOINED)}
    max_states = total_pat + 1
    next_tbl = [0] * (max_states * 256)
    out_cnt = [0] * max_states
    out_head = [-1] * max_states
    out_pat = [0] * n_pats
    out_len = [0] * n_pats
    out_link = [-1] * n_pats
    n_states = ac_build(
        patterns=span(pats_raw, 0, total_pat),
        offsets=span(offs_raw, 0, n_pats + 1),
        next_table=mut(next_tbl),
        out_count=mut(out_cnt),
        out_head=mut(out_head),
        out_pat=mut(out_pat),
        out_len=mut(out_len),
        out_link=mut(out_link),
    )

    templates = [{", ".join(f"u8({b})" for b in CHUNKS_FLAT)}]
    n_docs = {N_DOCS}
    doc_len = {DOC_LEN}
    corpus_buf = [u8(0)] * (n_docs * doc_len)
    for d in range(n_docs):
        tbase = (d % 4) * doc_len
        dbase = d * doc_len
        for j in range(doc_len):
            corpus_buf[dbase + j] = templates[tbase + j]
    corpus = span(corpus_buf, 0, n_docs * doc_len)
    nt = span(next_tbl, 0, n_states * 256)
    oc = span(out_cnt, 0, n_states)

    matched_docs = 0
    total_hits = 0
    for d in range(n_docs):
        doc = span(corpus, d * doc_len, doc_len)
        cnt = ac_count(text=doc, next_table=nt, out_count=oc, n_states=n_states)
        if cnt >= {MIN_HITS}:
            matched_docs += 1
            total_hits += cnt
    print(matched_docs)
    print(total_hits)
    return 0
'''


def main() -> int:
    pac = find_pac()
    pkg, py_root = ensure_native_built("ahocorasick-pa")

    with tempfile.TemporaryDirectory() as tmp:
        loop_so, pure_bin = compile_bench_targets(pac, pkg, PURE_PA_CODE, Path(tmp))
        extra = [str(py_root), str(loop_so.parent), str(N_DOCS), str(DOC_LEN), str(MIN_HITS)]
        py_ms, py_rss, py_rec = run_py_worker(WORKER_CODE, ["python", *extra], TRIALS)
        s_ms, s_rss, s_rec = run_py_worker(WORKER_CODE, ["single", *extra], TRIALS)
        b_ms, b_rss, b_rec = run_py_worker(WORKER_CODE, ["batch", *extra], TRIALS)
        pa_ms, pa_rss, pa_out = run_pure_pa_binary(pure_bin, TRIALS)

    lines = pa_out.splitlines()
    pa_res = [int(lines[0]), int(lines[1])]
    assert py_rec["result"] == s_rec["result"] == b_rec["result"] == pa_res, (
        f"Parity mismatch: py={py_rec['result']} single={s_rec['result']} batch={b_rec['result']} pa={pa_res}"
    )

    print_4way_table(
        f"Aho-Corasick multi-pattern scan ({N_DOCS:,} docs x {DOC_LEN}B = {N_DOCS*DOC_LEN//1024} KB, 16 patterns)",
        TRIALS,
        [
            ("Pure Python (Aho-Corasick DFA)", "CPython", py_ms, py_rss),
            ("Python + `ahocorasick-pa` (per-doc loop)", "CPython + Pa", s_ms, s_rss),
            ("Python + `ahocorasick-pa` (`loop-template` batch)", "CPython + Pa", b_ms, b_rss),
            ("Pure Pa binary (`from ahocorasick import ...`)", "Native (no Python)", pa_ms, pa_rss),
        ],
    )
    print(f"\nParity verified: matched_docs={pa_res[0]}, total_hits={pa_res[1]} (exact match across all 4 modes).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
