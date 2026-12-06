"""Recall, differential, persistence, adversarial, and loop-template E2E tests for hnsw-pa."""

from __future__ import annotations

import importlib.util
import math
import random
import shutil
import subprocess
import sys
from array import array
from pathlib import Path

import pytest

import hnsw_pa as hp

PKG_ROOT = Path(__file__).resolve().parent.parent


def _brute_force_topk(
    vectors: list[list[float]], query: list[float], k: int, metric: str
) -> list[tuple[int, float]]:
    scored: list[tuple[float, int]] = []
    q_norm = math.sqrt(sum(x * x for x in query))
    for idx, v in enumerate(vectors):
        if metric == "l2":
            d = math.sqrt(sum((a - b) * (a - b) for a, b in zip(query, v)))
        elif metric == "cosine":
            vn = math.sqrt(sum(x * x for x in v))
            if q_norm == 0.0 or vn == 0.0:
                d = 1.0
            else:
                cos = max(-1.0, min(1.0, sum(a * b for a, b in zip(query, v)) / (q_norm * vn)))
                d = 1.0 - cos
        else:
            d = -sum(a * b for a, b in zip(query, v))
        scored.append((d, idx))
    scored.sort()
    return [(idx, d) for d, idx in scored[:k]]


def test_package_metadata_and_pa_lib_dir() -> None:
    pa_dir = hp.pa_lib_dir()
    assert pa_dir.is_dir()
    assert (pa_dir / "hnsw.pa").is_file()
    assert hp._pa_libs_dir() == str(pa_dir)


@pytest.mark.parametrize("metric", ["l2", "cosine", "ip"])
def test_recall_at_10_against_exact_bruteforce(metric: str) -> None:
    rng = random.Random(2026)
    n, dim, n_q, k = 800, 24, 30, 10
    vecs = [[rng.gauss(0.0, 1.0) for _ in range(dim)] for _ in range(n)]
    # Normalize for IP so inner product induces well-separated neighbors
    if metric == "ip":
        for row in vecs:
            inv = 1.0 / math.sqrt(sum(x * x for x in row))
            for j in range(dim):
                row[j] *= inv

    idx = hp.HNSWIndex(dim=dim, metric=metric, m=16, ef_construction=120, ef_search=80, capacity=256, seed=7)
    assigned_ids = idx.add_batch(vecs)
    assert assigned_ids == list(range(n))
    assert len(idx) == n

    queries = [[rng.gauss(0.0, 1.0) for _ in range(dim)] for _ in range(n_q)]
    batch_res = idx.search_batch(queries, k=k)
    assert len(batch_res) == n_q

    total_hits = 0
    for q, got in zip(queries, batch_res):
        # Single search must match batch search identically
        single = idx.search(q, k=k)
        assert [(h.id, round(h.distance, 6)) for h in single] == [(h.id, round(h.distance, 6)) for h in got]
        truth = {tid for tid, _ in _brute_force_topk(vecs, q, k, metric)}
        found = {h.id for h in got}
        total_hits += len(truth & found)

    recall = total_hits / (n_q * k)
    assert recall >= 0.94, f"Recall@{k} for {metric} was {recall:.3f} (expected >= 0.94)"


def test_auto_growth_soft_delete_and_stats() -> None:
    rng = random.Random(99)
    dim = 16
    idx = hp.HNSWIndex(dim=dim, metric="l2", m=8, ef_construction=64, ef_search=40, capacity=8, seed=11)
    vecs = [[rng.uniform(-1.0, 1.0) for _ in range(dim)] for _ in range(180)]
    for i, v in enumerate(vecs):
        eid = idx.add(v, id=1000 + i)
        assert eid == 1000 + i

    st = idx.stats()
    assert st.n_nodes == 180
    assert st.active_nodes == 180
    assert st.capacity >= 180
    assert st.metric == "l2"

    # Exact self-match before deletion
    hits = idx.search(vecs[42], k=3)
    assert hits[0].id == 1042
    assert hits[0].distance < 1e-5

    # Soft delete removes 1042 from search results
    assert idx.mark_deleted(1042) is True
    assert idx.mark_deleted(999999) is False
    st2 = idx.stats()
    assert st2.n_nodes == 180
    assert st2.active_nodes == 179
    hits_after = idx.search(vecs[42], k=5)
    assert all(h.id != 1042 for h in hits_after)


def test_binary_persistence_save_load_and_integrity(tmp_path: Path) -> None:
    rng = random.Random(123)
    dim = 16
    idx = hp.HNSWIndex(dim=dim, metric="cosine", m=12, ef_construction=80, ef_search=50, capacity=32, seed=5)
    vecs = [[rng.gauss(0.0, 1.0) for _ in range(dim)] for _ in range(120)]
    idx.add_batch(vecs)
    idx.mark_deleted(5)

    q = [rng.gauss(0.0, 1.0) for _ in range(dim)]
    before = idx.search(q, k=5)

    save_path = tmp_path / "index.hnsw"
    idx.save(save_path)
    loaded = hp.HNSWIndex.load(save_path)
    after = loaded.search(q, k=5)

    assert loaded.stats().n_nodes == idx.stats().n_nodes
    assert loaded.stats().active_nodes == idx.stats().active_nodes
    assert [(h.id, round(h.distance, 6)) for h in after] == [(h.id, round(h.distance, 6)) for h in before]

    # Can continue inserting into loaded index
    new_id = loaded.add([1.0] + [0.0] * (dim - 1))
    assert new_id == 120
    assert loaded.search([1.0] + [0.0] * (dim - 1), k=1)[0].id == 120

    # Bit-flip tampering must fail SHA-256 verification
    corrupt = bytearray(save_path.read_bytes())
    corrupt[40] ^= 0xFF
    bad_path = tmp_path / "corrupt.hnsw"
    bad_path.write_bytes(corrupt)
    with pytest.raises(ValueError, match="SHA-256"):
        hp.HNSWIndex.load(bad_path)


def test_adversarial_inputs_and_buffer_safety() -> None:
    with pytest.raises(ValueError):
        hp.HNSWIndex(dim=0)
    with pytest.raises(ValueError):
        hp.HNSWIndex(dim=8, metric="hamming")
    idx = hp.HNSWIndex(dim=4, metric="l2", capacity=16)
    assert idx.search([1.0, 2.0, 3.0, 4.0], k=3) == []
    with pytest.raises(ValueError):
        idx.add([1.0, 2.0])
    with pytest.raises(ValueError):
        idx.add([1.0, float("nan"), 0.0, 0.0])
    with pytest.raises(ValueError):
        idx.add([1.0, float("inf"), 0.0, 0.0])
    idx.add([1.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        idx.search([1.0, float("nan"), 0.0, 0.0], k=1)
    with pytest.raises(ValueError):
        idx.search([1.0, 0.0, 0.0, 0.0], k=0)


def test_loop_template_end_to_end(tmp_path: Path) -> None:
    pac = shutil.which("pac")
    if pac is None:
        cand = Path(sys.executable).parent / "pac"
        if cand.is_file():
            pac = str(cand)
    if pac is None:
        pytest.skip("pac not found")
    template = PKG_ROOT / "loop-template" / "custom_batch.pa"
    ext = ".pyd" if sys.platform == "win32" else ".so"
    so_path = tmp_path / f"custom_batch{ext}"
    subprocess.run(
        [pac, "build", "--shared", "--mode", "prod", "-I", str(hp.pa_lib_dir()), str(template), "-o", str(so_path)],
        check=True,
    )
    spec = importlib.util.spec_from_file_location("custom_batch", so_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    dim = 8
    idx = hp.HNSWIndex(dim=dim, metric="l2", m=8, ef_construction=48, ef_search=32, capacity=64, seed=3)
    rng = random.Random(55)
    vecs = [[rng.uniform(-1.0, 1.0) for _ in range(dim)] for _ in range(40)]
    idx.add_batch(vecs)
    tags = array("q", [i % 3 for i in range(40)])  # 3 tenants: 0, 1, 2

    queries = array("f", vecs[0] + vecs[4])  # id 0 has tag 0, id 4 has tag 1
    out_ids = array("q", [0]) * (2 * 3)
    out_dst = array("d", [0.0]) * (2 * 3)
    out_cnt = array("q", [0]) * 2
    rc = mod.search_batch_filtered(
        queries, 2, 3, 24, 1, 10.0, tags,
        idx._hdr, idx._vectors, idx._inv_norms, idx._node_meta, idx._deleted,
        idx._links0, idx._upper_links, idx._visited,
        out_ids, out_dst, out_cnt,
    )
    assert rc == 2
    assert out_cnt[0] >= 1 and out_cnt[1] >= 1
    # Every returned ID must have tag == 1; query 1 (vecs[4], tag 1) must hit itself first!
    for i in range(out_cnt[0]):
        assert tags[out_ids[i]] == 1
    assert out_ids[3] == 4
    for i in range(out_cnt[1]):
        assert tags[out_ids[3 + i]] == 1
