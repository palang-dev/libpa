#!/usr/bin/env python3
"""Isolated 4-way benchmark for hnsw-pa (5,000 x 32-D Cosine ANN search + Recall@10)."""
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

N_VECS = 5_000
DIM = 32
N_QUERIES = 100
K = 10
M = 16
EF_CONSTRUCTION = 100
EF_SEARCH = 64
TRIALS = 3

WORKER_CODE = r'''
import array, heapq, json, math, time

mode, py_root, loop_dir, n_vecs, dim, n_q, k, m, ef_c, ef_s = (
    sys.argv[1], sys.argv[2], sys.argv[3],
    int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7]),
    int(sys.argv[8]), int(sys.argv[9]), int(sys.argv[10]),
)

# Deterministic clustered 32-D vectors (shared identically with Pure Pa binary)
vecs = array.array("f", [0.0] * (n_vecs * dim))
for i in range(n_vecs):
    base = i * dim
    c = i % 25
    for d in range(dim):
        v = math.sin(float((c + 1) * 13 + d * 7) * 0.31) + 0.35 * math.cos(float(i * 19 + d * 11) * 0.17)
        vecs[base + d] = v

queries = array.array("f", [0.0] * (n_q * dim))
for q in range(n_q):
    base = q * dim
    c = (q * 3) % 25
    for d in range(dim):
        v = math.sin(float((c + 1) * 13 + d * 7) * 0.31) + 0.30 * math.cos(float((q + 77) * 23 + d * 5) * 0.19)
        queries[base + d] = v

if mode == "python":
    # Exact pure-Python Cosine kNN scan (ground truth)
    v_rows = [list(vecs[i * dim : (i + 1) * dim]) for i in range(n_vecs)]
    inv_n = [1.0 / math.sqrt(sum(x * x for x in row)) for row in v_rows]
    q_rows = [list(queries[q * dim : (q + 1) * dim]) for q in range(n_q)]
    t0 = time.perf_counter()
    truth = []
    for qr in q_rows:
        qi = 1.0 / math.sqrt(sum(x * x for x in qr))
        heap = []
        for i in range(n_vecs):
            row = v_rows[i]
            dot = 0.0
            for d in range(dim):
                dot += qr[d] * row[d]
            dist = 1.0 - dot * qi * inv_n[i]
            if len(heap) < k:
                heapq.heappush(heap, (-dist, i))
            elif dist < -heap[0][0]:
                heapq.heapreplace(heap, (-dist, i))
        heap.sort(key=lambda t: (-t[0], t[1]))
        truth.append([i for _, i in heap])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    result = truth
elif mode == "single":
    sys.path.insert(0, py_root)
    import hnsw_pa as hp
    idx = hp.HNSWIndex(dim=dim, metric="cosine", m=m, ef_construction=ef_c, ef_search=ef_s, capacity=n_vecs, seed=42)
    idx.add_batch(vecs)
    mv_q = memoryview(queries)
    t0 = time.perf_counter()
    res = []
    for q in range(n_q):
        hits = idx.search(mv_q[q * dim : (q + 1) * dim], k=k, ef_search=ef_s)
        res.append([h.id for h in hits])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    result = res
elif mode == "batch":
    sys.path.insert(0, py_root)
    import hnsw_pa as hp
    idx = hp.HNSWIndex(dim=dim, metric="cosine", m=m, ef_construction=ef_c, ef_search=ef_s, capacity=n_vecs, seed=42)
    idx.add_batch(vecs)
    out_ids = array.array("q", [0]) * (n_q * k)
    out_dst = array.array("d", [0.0]) * (n_q * k)
    out_cnt = array.array("q", [0]) * n_q
    t0 = time.perf_counter()
    idx.search_batch_buffers(queries, n_q, k=k, ef_search=ef_s, out_ids=out_ids, out_dists=out_dst, out_counts=out_cnt)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    result = [list(out_ids[q * k : q * k + out_cnt[q]]) for q in range(n_q)]

print(json.dumps({"ms": elapsed_ms, "rss_mb": peak_rss_mb(), "result": result}))
'''

PURE_PA_CODE = f'''
from libpa.time import elapsed_ms, now_ns
from hnsw import hnsw_add_batch, hnsw_init, hnsw_search_batch


def main() -> int:
    n_vecs = {N_VECS}
    dim = {DIM}
    n_q = {N_QUERIES}
    k = {K}
    m = {M}
    m0 = {2 * M}
    ucap = n_vecs // 2

    in_vecs_buf = [f32(0.0)] * (n_vecs * dim)
    in_ids_buf = [0] * n_vecs
    for i in range(n_vecs):
        in_ids_buf[i] = i
        base = i * dim
        c = i % 25
        for d in range(dim):
            v = sin(float((c + 1) * 13 + d * 7) * 0.31) + 0.35 * cos(float(i * 19 + d * 11) * 0.17)
            in_vecs_buf[base + d] = f32(v)

    q_buf = [f32(0.0)] * (n_q * dim)
    for q in range(n_q):
        base = q * dim
        c = (q * 3) % 25
        for d in range(dim):
            v = sin(float((c + 1) * 13 + d * 7) * 0.31) + 0.30 * cos(float((q + 77) * 23 + d * 5) * 0.19)
            q_buf[base + d] = f32(v)

    hdr_buf = [0] * 12
    vecs_buf = [f32(0.0)] * (n_vecs * dim)
    inv_buf = [f32(0.0)] * n_vecs
    meta_buf = [0] * (n_vecs * 4)
    del_buf = [u8(0)] * n_vecs
    l0_buf = [0] * (n_vecs * m0)
    up_buf = [0] * (ucap * (m + 1))
    vis_buf = [0] * n_vecs

    hdr = span(hdr_buf, 0, 12)
    vecs = span(vecs_buf, 0, n_vecs * dim)
    inv = span(inv_buf, 0, n_vecs)
    meta = span(meta_buf, 0, n_vecs * 4)
    dels = span(del_buf, 0, n_vecs)
    l0 = span(l0_buf, 0, n_vecs * m0)
    up = span(up_buf, 0, ucap * (m + 1))
    vis = span(vis_buf, 0, n_vecs)

    hnsw_init(hdr=mut(hdr), dim=dim, m=m, m0=m0, metric=1, seed=42, capacity=n_vecs, upper_cap=ucap)
    hnsw_add_batch(
        vecs=span(in_vecs_buf, 0, n_vecs * dim), ext_ids=span(in_ids_buf, 0, n_vecs),
        n_add=n_vecs, ef_construction={EF_CONSTRUCTION},
        hdr=mut(hdr), vectors=mut(vecs), inv_norms=mut(inv), node_meta=mut(meta),
        deleted=mut(dels), links0=mut(l0), upper_links=mut(up), visited=mut(vis),
    )

    out_ids_buf = [0] * (n_q * k)
    out_dst_buf = [0.0] * (n_q * k)
    out_cnt_buf = [0] * n_q
    out_ids = span(out_ids_buf, 0, n_q * k)
    out_dst = span(out_dst_buf, 0, n_q * k)
    out_cnt = span(out_cnt_buf, 0, n_q)

    t0 = now_ns()
    hnsw_search_batch(
        queries=span(q_buf, 0, n_q * dim), n_queries=n_q, k=k, ef_search={EF_SEARCH},
        hdr=mut(hdr), vectors=vecs, inv_norms=inv, node_meta=meta, deleted=dels,
        links0=l0, upper_links=up, visited=mut(vis),
        out_ids=mut(out_ids), out_dists=mut(out_dst), out_counts=mut(out_cnt),
    )
    t1 = now_ns()
    chk = 0
    for i in range(n_q * k):
        chk += out_ids[i]
    print(elapsed_ms(t0, t1))
    print(chk)
    return 0
'''


def main() -> int:
    pac = find_pac()
    pkg, py_root = ensure_native_built("hnsw-pa")

    with tempfile.TemporaryDirectory() as tmp:
        loop_so, pure_bin = compile_bench_targets(pac, pkg, PURE_PA_CODE, Path(tmp))
        extra = [
            str(py_root), str(loop_so.parent),
            str(N_VECS), str(DIM), str(N_QUERIES), str(K),
            str(M), str(EF_CONSTRUCTION), str(EF_SEARCH),
        ]
        py_ms, py_rss, py_rec = run_py_worker(WORKER_CODE, ["python", *extra], TRIALS)
        s_ms, s_rss, s_rec = run_py_worker(WORKER_CODE, ["single", *extra], TRIALS)
        b_ms, b_rss, b_rec = run_py_worker(WORKER_CODE, ["batch", *extra], TRIALS)
        _, pa_rss, pa_out = run_pure_pa_binary(pure_bin, TRIALS)

    lines = pa_out.splitlines()
    pa_search_ms = float(lines[0])
    pa_chk = int(lines[1])

    # Exact parity across single, batch, and pure Pa HNSW modes!
    assert s_rec["result"] == b_rec["result"], "Single vs batch HNSW result mismatch"
    batch_chk = sum(x for row in b_rec["result"] for x in row)
    assert batch_chk == pa_chk, f"Batch vs pure Pa HNSW checksum mismatch: {batch_chk} != {pa_chk}"

    # Compute exact Recall@10 vs brute-force ground truth
    truth = py_rec["result"]
    found = b_rec["result"]
    hits = sum(len(set(t) & set(f)) for t, f in zip(truth, found))
    recall = hits / (N_QUERIES * K)

    print_4way_table(
        f"HNSW Cosine top-{K} ANN search ({N_VECS:,} x {DIM}-D float32, {N_QUERIES} queries, M={M}, ef={EF_SEARCH})",
        TRIALS,
        [
            ("Pure Python (exact Cosine brute-force)", "CPython", py_ms, py_rss),
            ("Python + `hnsw-pa` (per-query `search`)", "CPython + Pa", s_ms, s_rss),
            ("Python + `hnsw-pa` (`search_batch_buffers`)", "CPython + Pa", b_ms, b_rss),
            ("Pure Pa binary (`hnsw_search_batch`)", "Native (no Python)", pa_search_ms, pa_rss),
        ],
    )
    print(f"\nRecall@{K} vs exact brute-force: {recall * 100:.1f}% ({hits}/{N_QUERIES * K}); 100% exact parity across all 3 HNSW modes (chk={pa_chk}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
