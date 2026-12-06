"""bm25_pa — Native LLVM-compiled Okapi BM25 lexical scoring over flat CSR token corpora."""
from __future__ import annotations

import array
import math
from collections.abc import Sequence
from pathlib import Path

from . import _native

__all__ = [
    "bm25_idf",
    "tokenize_hashes",
    "score_csr_batch",
    "topk_csr_batch",
    "BM25Index",
]


def _pa_libs_dir() -> str:
    """Entry point for `pa_lang.libs` so pure Pa projects can `from bm25 import ...` directly."""
    bundled = Path(__file__).resolve().parent / "_pa"
    if bundled.is_dir():
        return str(bundled)
    return str(Path(__file__).resolve().parents[2] / "pa")


def bm25_idf(n_docs: int, df: int) -> float:
    """Return standard non-negative Okapi BM25 IDF: log(1 + (N - df + 0.5) / (df + 0.5))."""
    if not isinstance(n_docs, int) or isinstance(n_docs, bool) or n_docs <= 0:
        raise ValueError(f"n_docs must be a positive int, got {n_docs}")
    if not isinstance(df, int) or isinstance(df, bool) or df < 0 or df > n_docs:
        raise ValueError(f"df must be in 0..{n_docs}, got {df}")
    return _native.bm25_idf_export(n_docs, df)


def tokenize_hashes(text: str | bytes | bytearray | memoryview) -> array.array:
    """Tokenize UTF-8 text into ASCII-lowercased 64-bit FNV-1a token hashes (`array('Q')`)."""
    raw = text.encode("utf-8") if isinstance(text, str) else text
    n = len(raw)
    if n == 0:
        return array.array("Q")
    cap = min(max(16, (n + 1) // 2), n)
    out = array.array("Q", [0]) * cap
    cnt = _native.tokenize_hash_bytes_export(raw, out)
    if cnt > cap:
        out = array.array("Q", [0]) * cnt
        cnt = _native.tokenize_hash_bytes_export(raw, out)
    del out[cnt:]
    return out


def _as_u64_buf(data: Sequence[int] | array.array | memoryview) -> array.array | memoryview:
    if isinstance(data, array.array) and data.typecode == "Q":
        return data
    if isinstance(data, memoryview) and data.format == "Q" and data.c_contiguous:
        return data
    return array.array("Q", (int(x) for x in data))


def _as_i64_buf(data: Sequence[int] | array.array | memoryview) -> array.array | memoryview:
    if isinstance(data, array.array) and data.typecode == "q":
        return data
    if isinstance(data, memoryview) and data.format == "q" and data.c_contiguous:
        return data
    return array.array("q", (int(x) for x in data))


def _as_f64_buf(data: Sequence[float] | array.array | memoryview) -> array.array | memoryview:
    if isinstance(data, array.array) and data.typecode == "d":
        return data
    if isinstance(data, memoryview) and data.format == "d" and data.c_contiguous:
        return data
    return array.array("d", (float(x) for x in data))


def score_csr_batch(
    doc_tokens: array.array | memoryview,
    doc_offsets: array.array | memoryview,
    q_terms: Sequence[int] | array.array | memoryview,
    q_idfs: Sequence[float] | array.array | memoryview,
    avgdl: float,
    *,
    k1: float = 1.5,
    b: float = 0.75,
    out_scores: array.array | memoryview | None = None,
) -> array.array | memoryview:
    """Zero-copy Okapi BM25 scoring over a flat CSR token corpus."""
    tb = _as_u64_buf(doc_tokens)
    ob = _as_i64_buf(doc_offsets)
    qt = _as_u64_buf(q_terms)
    qi = _as_f64_buf(q_idfs)
    if len(ob) < 1:
        raise ValueError("doc_offsets must have length n_docs + 1")
    n_docs = len(ob) - 1
    out = out_scores if out_scores is not None else array.array("d", [0.0]) * n_docs
    rc = _native.bm25_score_batch_export(tb, ob, qt, qi, float(avgdl), float(k1), float(b), out)
    if rc < 0:
        raise ValueError("invalid CSR offsets, BM25 parameters, or output buffer length")
    return out


def topk_csr_batch(
    doc_tokens: array.array | memoryview,
    doc_offsets: array.array | memoryview,
    q_terms: Sequence[int] | array.array | memoryview,
    q_idfs: Sequence[float] | array.array | memoryview,
    avgdl: float,
    k: int,
    *,
    k1: float = 1.5,
    b: float = 0.75,
    out_indices: array.array | memoryview | None = None,
    out_scores: array.array | memoryview | None = None,
) -> tuple[array.array | memoryview, array.array | memoryview, int]:
    """Zero-copy Okapi BM25 top-K ranking over a flat CSR token corpus."""
    tb = _as_u64_buf(doc_tokens)
    ob = _as_i64_buf(doc_offsets)
    qt = _as_u64_buf(q_terms)
    qi = _as_f64_buf(q_idfs)
    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError(f"k must be a positive integer, got {k}")
    oi = out_indices if out_indices is not None else array.array("q", [0]) * k
    os_ = out_scores if out_scores is not None else array.array("d", [0.0]) * k
    cnt = _native.bm25_topk_batch_export(tb, ob, qt, qi, float(avgdl), float(k1), float(b), k, oi, os_)
    if cnt < 0:
        raise ValueError("invalid CSR offsets, BM25 parameters, or top-K buffer length")
    return (oi, os_, cnt)


class BM25Index:
    """Flat-CSR Okapi BM25 index supporting raw text or pre-tokenized integer token corpora."""

    __slots__ = ("_tokens", "_offsets", "_df", "_n_docs", "_avgdl", "k1", "b")

    def __init__(
        self,
        corpus: Sequence[str | bytes | Sequence[int]],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if not math.isfinite(k1) or k1 < 0.0:
            raise ValueError(f"k1 must be finite and >= 0, got {k1}")
        if not math.isfinite(b) or b < 0.0 or b > 1.0:
            raise ValueError(f"b must be finite in [0, 1], got {b}")
        self.k1 = float(k1)
        self.b = float(b)

        tokens = array.array("Q")
        offsets = array.array("q", [0])
        df: dict[int, int] = {}

        for doc in corpus:
            if isinstance(doc, (str, bytes, bytearray, memoryview)):
                doc_toks = tokenize_hashes(doc)
            else:
                doc_toks = array.array("Q", (int(t) for t in doc))
            tokens.extend(doc_toks)
            offsets.append(len(tokens))
            for tok in set(doc_toks):
                df[tok] = df.get(tok, 0) + 1

        self._tokens = tokens
        self._offsets = offsets
        self._df = df
        self._n_docs = len(corpus)
        self._avgdl = (len(tokens) / self._n_docs) if self._n_docs > 0 and len(tokens) > 0 else 1.0

    def __len__(self) -> int:
        return self._n_docs

    @property
    def avgdl(self) -> float:
        return self._avgdl

    @property
    def csr_buffers(self) -> tuple[array.array, array.array]:
        """Return contiguous `(doc_tokens, doc_offsets)` buffers for zero-copy `loop-template` use."""
        return (self._tokens, self._offsets)

    def encode_query(self, query: str | bytes | Sequence[int]) -> tuple[array.array, array.array]:
        """Convert a query into `(q_terms, q_idfs)` zero-copy arrays."""
        if isinstance(query, (str, bytes, bytearray, memoryview)):
            q_terms = tokenize_hashes(query)
        else:
            q_terms = array.array("Q", (int(t) for t in query))
        n = self._n_docs
        if n == 0:
            q_idfs = array.array("d", [0.0] * len(q_terms))
        else:
            q_idfs = array.array(
                "d",
                (_native.bm25_idf_export(n, self._df.get(t, 0)) for t in q_terms),
            )
        return (q_terms, q_idfs)

    def score_doc(self, query: str | bytes | Sequence[int], doc_index: int) -> float:
        """Score a single document by index."""
        if doc_index < 0 or doc_index >= self._n_docs:
            raise IndexError(f"doc_index {doc_index} out of range for {self._n_docs} docs")
        q_terms, q_idfs = self.encode_query(query)
        s = self._offsets[doc_index]
        e = self._offsets[doc_index + 1]
        doc_view = memoryview(self._tokens)[s:e]
        sc = _native.bm25_score_doc_export(doc_view, q_terms, q_idfs, self._avgdl, self.k1, self.b)
        if sc < 0.0:
            raise ValueError("invalid query parameters")
        return sc

    def score_all(
        self,
        query: str | bytes | Sequence[int],
        *,
        out_scores: array.array | memoryview | None = None,
    ) -> array.array | memoryview:
        """Score every document in the corpus in one zero-copy native call."""
        q_terms, q_idfs = self.encode_query(query)
        return score_csr_batch(
            self._tokens,
            self._offsets,
            q_terms,
            q_idfs,
            self._avgdl,
            k1=self.k1,
            b=self.b,
            out_scores=out_scores,
        )

    def top_k(self, query: str | bytes | Sequence[int], k: int = 10) -> list[tuple[int, float]]:
        """Return up to `k` highest-scoring `(doc_index, score)` pairs sorted descending."""
        if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
            raise ValueError(f"k must be a positive integer, got {k}")
        if self._n_docs == 0:
            return []
        q_terms, q_idfs = self.encode_query(query)
        oi, os_, cnt = topk_csr_batch(
            self._tokens,
            self._offsets,
            q_terms,
            q_idfs,
            self._avgdl,
            k,
            k1=self.k1,
            b=self.b,
        )
        return [(oi[i], os_[i]) for i in range(cnt)]
