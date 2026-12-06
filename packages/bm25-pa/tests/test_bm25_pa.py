"""Differential, edge-case, adversarial, and loop-template E2E tests for bm25-pa."""
from __future__ import annotations

import array
import importlib
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import bm25_pa
from bm25_pa import BM25Index, _native, bm25_idf, score_csr_batch, tokenize_hashes, topk_csr_batch

PKG_DIR = Path(__file__).resolve().parent.parent
SHARED_EXT = ".pyd" if sys.platform == "win32" else ".so"


def ref_tokenize(text: str) -> list[str]:
    # Matches ASCII alphanumeric + non-ASCII UTF-8 token runs, lowercased ASCII
    raw = text.encode("utf-8")
    out: list[bytes] = []
    cur = bytearray()
    for b in raw:
        is_tok = (b >= 128) or (48 <= b <= 57) or (65 <= b <= 90) or (97 <= b <= 122)
        if is_tok:
            cur.append(b + 32 if 65 <= b <= 90 else b)
        elif cur:
            out.append(bytes(cur))
            cur.clear()
    if cur:
        out.append(bytes(cur))
    return [t.decode("utf-8") for t in out]


def ref_bm25_scores(corpus: list[str], query: str, k1: float = 1.5, b: float = 0.75) -> list[float]:
    docs = [ref_tokenize(d) for d in corpus]
    n = len(docs)
    avgdl = sum(len(d) for d in docs) / n if n > 0 else 1.0
    df: dict[str, int] = {}
    for d in docs:
        for tok in set(d):
            df[tok] = df.get(tok, 0) + 1
    q_toks = ref_tokenize(query)
    scores: list[float] = []
    for d in docs:
        dl = len(d)
        if dl == 0:
            scores.append(0.0)
            continue
        norm = k1 * (1.0 - b + b * dl / avgdl)
        s = 0.0
        for qt in q_toks:
            tf = d.count(qt)
            if tf > 0:
                idf = math.log(1.0 + (n - df.get(qt, 0) + 0.5) / (df.get(qt, 0) + 0.5))
                s += idf * (tf * (k1 + 1.0)) / (tf + norm)
        scores.append(s)
    return scores


def test_package_name_and_pa_libs_entry():
    assert bm25_pa.__name__ == "bm25_pa"
    pa_dir = Path(bm25_pa._pa_libs_dir())
    assert (pa_dir / "bm25.pa").is_file()


def test_idf_and_tokenizer_parity():
    for n, df in [(10, 0), (10, 1), (10, 5), (10, 10), (1000, 42)]:
        expected = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
        assert math.isclose(bm25_idf(n, df), expected, abs_tol=1e-12)
    h1 = tokenize_hashes("Hello, World! LLVM-O2")
    h2 = tokenize_hashes("hello world llvm o2")
    assert list(h1) == list(h2)
    assert len(h1) == 4
    assert len(tokenize_hashes("")) == 0


def test_bm25_differential_scores_and_topk():
    corpus = [
        "Pa programming language compiles Python syntax via LLVM to native speed",
        "Zero copy buffer protocol avoids memory allocation across Python boundary",
        "Okapi BM25 lexical ranking scores documents over flat CSR token arrays",
        "LLVM native compilation eliminates Python loop overhead in hot kernels",
        "",
        "Spatial KD-Tree search and WGS84 UTM projection in native LLVM",
        "BM25 top-K ranking with pre-allocated buffers and LLVM optimization",
    ]
    idx = BM25Index(corpus, k1=1.5, b=0.75)
    assert len(idx) == len(corpus)

    for query in [
        "LLVM native Python",
        "BM25 ranking CSR",
        "zero copy LLVM",
        "nonexistent_token_xyz",
        "llvm llvm",
    ]:
        expected = ref_bm25_scores(corpus, query, k1=1.5, b=0.75)
        got = list(idx.score_all(query))
        for g, e in zip(got, expected):
            assert math.isclose(g, e, rel_tol=1e-12, abs_tol=1e-12)

        # Single-doc parity (token CSR + raw byte-span kernel)
        q_terms, q_idfs = idx.encode_query(query)
        for i, doc_text in enumerate(corpus):
            assert math.isclose(idx.score_doc(query, i), expected[i], abs_tol=1e-12)
            raw_sc = _native.bm25_score_bytes_doc_export(
                doc_text.encode("utf-8"), q_terms, q_idfs, idx.avgdl, idx.k1, idx.b
            )
            assert math.isclose(raw_sc, expected[i], abs_tol=1e-12)

        # Top-K parity with deterministic tie-breaking (-score, doc_idx)
        k = 4
        expected_topk = sorted(enumerate(expected), key=lambda p: (-p[1], p[0]))[:k]
        got_topk = idx.top_k(query, k=k)
        assert [i for i, _ in got_topk] == [i for i, _ in expected_topk]
        for (_, gs), (_, es) in zip(got_topk, expected_topk):
            assert math.isclose(gs, es, abs_tol=1e-12)


def test_pretokenized_int_corpus_and_large_query():
    # Pre-tokenized integer IDs + query with > 64 terms (exercises _score_doc_large_q fallback)
    corpus = [[1, 2, 3, 2], [4, 5, 6], [1, 7, 8, 9, 10, 1]]
    idx = BM25Index(corpus)
    big_q = list(range(1, 80))
    scores = idx.score_all(big_q)
    assert scores[2] > scores[0] > 0.0
    assert scores[1] > 0.0


def test_adversarial_inputs_and_buffer_safety():
    # Empty corpus
    empty = BM25Index([])
    assert len(empty) == 0
    assert empty.top_k("hello", k=5) == []
    assert len(empty.score_all("hello")) == 0

    # Invalid hyperparameters / NaN / Inf
    with pytest.raises(ValueError):
        BM25Index(["a"], k1=-0.1)
    with pytest.raises(ValueError):
        BM25Index(["a"], b=1.5)
    with pytest.raises(ValueError):
        BM25Index(["a"], k1=float("nan"))
    with pytest.raises(ValueError):
        bm25_idf(0, 0)
    with pytest.raises(ValueError):
        bm25_idf(5, 6)

    idx = BM25Index(["hello world", "foo bar"])
    tokens, offsets = idx.csr_buffers
    q_terms, q_idfs = idx.encode_query("hello")

    # Invalid CSR offsets (negative, non-monotonic, out-of-bounds) -> -1 -> ValueError
    for bad_off in (
        array.array("q", [-1, 2, 4]),
        array.array("q", [0, 3, 2]),
        array.array("q", [0, 2, 999]),
    ):
        with pytest.raises(ValueError):
            score_csr_batch(tokens, bad_off, q_terms, q_idfs, idx.avgdl)
        with pytest.raises(ValueError):
            topk_csr_batch(tokens, bad_off, q_terms, q_idfs, idx.avgdl, 1)

    # NaN in q_idfs rejected
    bad_idfs = array.array("d", [float("nan")])
    with pytest.raises(ValueError):
        score_csr_batch(tokens, offsets, q_terms, bad_idfs, idx.avgdl)

    # Read-only buffer passed to writable output span
    ro_f64 = memoryview(bytes(16)).cast("d")
    with pytest.raises((BufferError, TypeError)):
        _native.bm25_score_batch_export(tokens, offsets, q_terms, q_idfs, idx.avgdl, 1.5, 0.75, ro_f64)

    # Mismatched dtype (int64 instead of uint64 for tokens)
    bad_tokens = array.array("q", [1, 2, 3, 4])
    out = array.array("d", [0.0, 0.0])
    with pytest.raises((TypeError, ValueError)):
        _native.bm25_score_batch_export(bad_tokens, offsets, q_terms, q_idfs, idx.avgdl, 1.5, 0.75, out)

    # Overlapping / aliased buffers (q_idfs aliased with out_scores)
    shared = array.array("d", [1.0, 1.0])
    qt2 = array.array("Q", [q_terms[0], q_terms[0]])
    with pytest.raises((BufferError, ValueError)):
        _native.bm25_score_batch_export(tokens, offsets, qt2, shared, idx.avgdl, 1.5, 0.75, shared)


def test_loop_template_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pac = (
        os.environ.get("PA_PAC")
        or shutil.which("pac")
        or str(PKG_DIR.parent.parent.parent / "pa" / ".venv" / "bin" / "pac")
    )
    so_path = tmp_path / f"custom_batch{SHARED_EXT}"
    subprocess.run(
        [
            pac, "build", "--shared", "--mode", "prod",
            "-I", str(PKG_DIR / "pa"),
            str(PKG_DIR / "loop-template" / "custom_batch.pa"),
            "-o", str(so_path),
        ],
        check=True,
    )
    assert so_path.is_file()

    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    mod = importlib.import_module("custom_batch")

    idx = BM25Index([
        "llvm native compiler",
        "python runtime loop",
        "llvm zero copy compiler",
    ])
    tokens, offsets = idx.csr_buffers
    q_terms, q_idfs = idx.encode_query("llvm compiler")
    boosts = array.array("d", [1.0, 1.0, 2.0])
    out_i = array.array("q", [0, 0])
    out_s = array.array("d", [0.0, 0.0])

    cnt = mod.boosted_topk_batch(
        tokens, offsets, boosts, q_terms, q_idfs, idx.avgdl, idx.k1, idx.b, 0.01, 2, out_i, out_s
    )
    assert cnt == 2
    # Doc 2 has 2.0x boost, so it must rank first above doc 0
    assert list(out_i[:cnt]) == [2, 0]
    assert out_s[0] > out_s[1] > 0.0

    # Invalid boosts length must return -1 safely
    assert mod.boosted_topk_batch(
        tokens, offsets, array.array("d", [1.0]), q_terms, q_idfs,
        idx.avgdl, idx.k1, idx.b, 0.0, 2, out_i, out_s
    ) == -1
