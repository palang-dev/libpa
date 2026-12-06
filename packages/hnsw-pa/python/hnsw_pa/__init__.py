"""hnsw-pa: Zero-dependency flat-array HNSW approximate nearest neighbor index compiled from Pa."""

from __future__ import annotations

import hashlib
import struct
from array import array
from pathlib import Path
from typing import NamedTuple, Sequence

from . import _native

__all__ = [
    "HNSWIndex",
    "HnswStats",
    "SearchHit",
    "__version__",
    "pa_lib_dir",
]

__version__ = "0.1.0"

_MAGIC = b"HNSWPA01"
_METRICS = {"l2": 0, "euclidean": 0, "cosine": 1, "ip": 2, "dot": 2}
_METRIC_NAMES = {0: "l2", 1: "cosine", 2: "ip"}


class SearchHit(NamedTuple):
    id: int
    distance: float


class HnswStats(NamedTuple):
    n_nodes: int
    active_nodes: int
    max_level: int
    upper_used: int
    capacity: int
    dim: int
    m: int
    metric: str


def _as_f32(vec: Sequence[float] | array) -> array:
    if isinstance(vec, array) and vec.typecode == "f":
        return vec
    return array("f", vec)


def _flatten_f32(vecs: Sequence[Sequence[float]] | array, dim: int) -> tuple[array, int]:
    if isinstance(vecs, array) and vecs.typecode == "f":
        if len(vecs) % dim != 0:
            raise ValueError(f"flat float32 buffer length {len(vecs)} is not a multiple of dim={dim}")
        return vecs, len(vecs) // dim
    flat = array("f")
    n = 0
    for row in vecs:
        if len(row) != dim:
            raise ValueError(f"vector {n} has length {len(row)}, expected dim={dim}")
        flat.extend(row)
        n += 1
    return flat, n


class HNSWIndex:
    """Flat-array Hierarchical Navigable Small World (HNSW) ANN vector index.

    Supports L2 ('l2'), Cosine ('cosine'), and Inner Product ('ip') metrics,
    soft deletion, zero-copy batch search, and integrity-checked binary save/load.
    """

    __slots__ = (
        "_hdr",
        "_vectors",
        "_inv_norms",
        "_node_meta",
        "_deleted",
        "_links0",
        "_upper_links",
        "_visited",
        "_ef_construction",
        "_ef_search",
        "_next_id",
    )

    def __init__(
        self,
        dim: int,
        *,
        metric: str = "cosine",
        m: int = 16,
        m0: int | None = None,
        ef_construction: int = 100,
        ef_search: int = 50,
        capacity: int = 1024,
        seed: int = 42,
    ) -> None:
        key = metric.lower()
        if key not in _METRICS:
            raise ValueError(f"unsupported metric {metric!r}; choose 'l2', 'cosine', or 'ip'")
        if dim <= 0 or m < 2 or ef_construction < 1 or ef_search < 1 or capacity <= 0:
            raise ValueError("dim > 0, m >= 2, ef_construction >= 1, ef_search >= 1, capacity > 0 required")
        m0_val = (2 * m) if m0 is None else int(m0)
        if m0_val < m:
            raise ValueError("m0 must be >= m")

        cap = int(capacity)
        upper_cap = max(64, cap // 4)
        self._hdr = array("q", [0]) * 12
        self._vectors = array("f", [0.0]) * (cap * dim)
        self._inv_norms = array("f", [0.0]) * cap
        self._node_meta = array("q", [0]) * (cap * 4)
        self._deleted = bytearray(cap)
        self._links0 = array("q", [0]) * (cap * m0_val)
        self._upper_links = array("q", [0]) * (upper_cap * (m + 1))
        self._visited = array("q", [0]) * cap
        self._ef_construction = int(ef_construction)
        self._ef_search = int(ef_search)
        self._next_id = 0

        rc = int(
            _native.init_index(
                self._hdr, int(dim), int(m), m0_val, _METRICS[key], int(seed), cap, upper_cap
            )
        )
        if rc != 0:
            raise ValueError("failed to initialize HNSW index")

    @property
    def dim(self) -> int:
        return int(self._hdr[3])

    @property
    def m(self) -> int:
        return int(self._hdr[4])

    @property
    def metric(self) -> str:
        return _METRIC_NAMES[int(self._hdr[6])]

    @property
    def ef_search(self) -> int:
        return self._ef_search

    @ef_search.setter
    def ef_search(self, value: int) -> None:
        if value < 1:
            raise ValueError("ef_search must be >= 1")
        self._ef_search = int(value)

    def __len__(self) -> int:
        return int(self._hdr[0])

    def _grow_capacity(self, min_cap: int) -> None:
        old_cap = int(self._hdr[11])
        if min_cap <= old_cap:
            return
        new_cap = old_cap
        while new_cap < min_cap:
            new_cap = max(new_cap * 2, 64)
        delta = new_cap - old_cap
        dim = int(self._hdr[3])
        m0 = int(self._hdr[5])
        self._vectors.extend(array("f", [0.0]) * (delta * dim))
        self._inv_norms.extend(array("f", [0.0]) * delta)
        self._node_meta.extend(array("q", [0]) * (delta * 4))
        self._deleted.extend(bytearray(delta))
        self._links0.extend(array("q", [0]) * (delta * m0))
        self._visited.extend(array("q", [0]) * delta)
        self._hdr[11] = new_cap

    def _grow_upper(self) -> None:
        old_ucap = int(self._hdr[9])
        new_ucap = max(old_ucap * 2, 64)
        stride = int(self._hdr[4]) + 1
        self._upper_links.extend(array("q", [0]) * ((new_ucap - old_ucap) * stride))
        self._hdr[9] = new_ucap

    def add(self, vector: Sequence[float] | array, id: int | None = None) -> int:
        """Insert a single float32 vector and return its external ID."""
        v = _as_f32(vector)
        if len(v) != self.dim:
            raise ValueError(f"vector length {len(v)} does not match index dim={self.dim}")
        ext_id = self._next_id if id is None else int(id)
        if ext_id >= self._next_id:
            self._next_id = ext_id + 1
        self._grow_capacity(len(self) + 1)
        while True:
            rc = int(
                _native.add_one(
                    v,
                    ext_id,
                    self._ef_construction,
                    self._hdr,
                    self._vectors,
                    self._inv_norms,
                    self._node_meta,
                    self._deleted,
                    self._links0,
                    self._upper_links,
                    self._visited,
                )
            )
            if rc == -2:
                self._grow_upper()
                continue
            if rc < 0:
                raise ValueError("invalid vector (contains NaN/Inf or bad index state)")
            return ext_id

    def add_batch(
        self,
        vectors: Sequence[Sequence[float]] | array,
        ids: Sequence[int] | array | None = None,
    ) -> list[int]:
        """Insert a batch of vectors in native code (auto-growing buffers if needed)."""
        dim = self.dim
        flat, n_add = _flatten_f32(vectors, dim)
        if n_add == 0:
            return []
        if ids is None:
            start_id = self._next_id
            id_arr = array("q", range(start_id, start_id + n_add))
            self._next_id = start_id + n_add
        else:
            id_arr = ids if (isinstance(ids, array) and ids.typecode == "q") else array("q", ids)
            if len(id_arr) != n_add:
                raise ValueError(f"ids length {len(id_arr)} does not match n_add={n_add}")
            max_id = max(id_arr)
            if max_id >= self._next_id:
                self._next_id = int(max_id) + 1

        self._grow_capacity(len(self) + n_add)
        done = 0
        mv_flat = memoryview(flat)
        mv_ids = memoryview(id_arr)
        while done < n_add:
            before = len(self)
            rem = n_add - done
            rc = int(
                _native.add_batch(
                    mv_flat[done * dim :],
                    mv_ids[done:],
                    rem,
                    self._ef_construction,
                    self._hdr,
                    self._vectors,
                    self._inv_norms,
                    self._node_meta,
                    self._deleted,
                    self._links0,
                    self._upper_links,
                    self._visited,
                )
            )
            inserted_now = len(self) - before
            done += inserted_now
            if rc == -2:
                self._grow_upper()
                continue
            if rc < 0:
                raise ValueError("invalid batch vector (contains NaN/Inf or bad buffer shape)")
        return list(id_arr)

    def search(
        self,
        query: Sequence[float] | array,
        k: int = 10,
        ef_search: int | None = None,
    ) -> list[SearchHit]:
        """Find up to k approximate nearest active neighbors for a single query."""
        if k <= 0:
            raise ValueError("k must be > 0")
        ef = self._ef_search if ef_search is None else int(ef_search)
        if ef < 1:
            raise ValueError("ef_search must be >= 1")
        q = _as_f32(query)
        if len(q) != self.dim:
            raise ValueError(f"query length {len(q)} does not match index dim={self.dim}")
        out_ids = array("q", [0]) * k
        out_dists = array("d", [0.0]) * k
        got = int(
            _native.search_one(
                q,
                int(k),
                ef,
                self._hdr,
                self._vectors,
                self._inv_norms,
                self._node_meta,
                self._deleted,
                self._links0,
                self._upper_links,
                self._visited,
                out_ids,
                out_dists,
            )
        )
        if got < 0:
            raise ValueError("invalid query vector (contains NaN/Inf or bad index state)")
        return [SearchHit(int(out_ids[i]), float(out_dists[i])) for i in range(got)]

    def search_batch_buffers(
        self,
        queries: array,
        n_queries: int,
        k: int = 10,
        ef_search: int | None = None,
        out_ids: array | None = None,
        out_dists: array | None = None,
        out_counts: array | None = None,
    ) -> tuple[array, array, array]:
        """Zero-copy batch kNN search writing directly into flat pre-allocated buffers."""
        if n_queries < 0 or k <= 0:
            raise ValueError("n_queries >= 0 and k > 0 required")
        ef = self._ef_search if ef_search is None else int(ef_search)
        ids_buf = out_ids if out_ids is not None else array("q", [0]) * (n_queries * k)
        dst_buf = out_dists if out_dists is not None else array("d", [0.0]) * (n_queries * k)
        cnt_buf = out_counts if out_counts is not None else array("q", [0]) * n_queries
        rc = int(
            _native.search_batch(
                queries,
                int(n_queries),
                int(k),
                ef,
                self._hdr,
                self._vectors,
                self._inv_norms,
                self._node_meta,
                self._deleted,
                self._links0,
                self._upper_links,
                self._visited,
                ids_buf,
                dst_buf,
                cnt_buf,
            )
        )
        if rc < 0:
            raise ValueError("invalid batch query buffer, NaN/Inf values, or mismatched output shapes")
        return ids_buf, dst_buf, cnt_buf

    def search_batch(
        self,
        queries: Sequence[Sequence[float]] | array,
        k: int = 10,
        ef_search: int | None = None,
    ) -> list[list[SearchHit]]:
        """Run batch kNN search for multiple queries in one native call."""
        flat, n_q = _flatten_f32(queries, self.dim)
        if n_q == 0:
            return []
        ids_buf, dst_buf, cnt_buf = self.search_batch_buffers(flat, n_q, k=k, ef_search=ef_search)
        results: list[list[SearchHit]] = []
        for i in range(n_q):
            cnt = int(cnt_buf[i])
            base = i * k
            results.append([SearchHit(int(ids_buf[base + j]), float(dst_buf[base + j])) for j in range(cnt)])
        return results

    def mark_deleted(self, id: int) -> bool:
        """Soft-delete a vector by external ID (skipped in search results)."""
        rc = int(_native.mark_deleted(self._hdr, self._node_meta, self._deleted, int(id)))
        if rc < 0:
            raise ValueError("invalid index state")
        return rc == 1

    def stats(self) -> HnswStats:
        """Return index statistics (total nodes, active nodes, max level, upper pool usage)."""
        n_nodes, active, max_level, upper_used, valid = _native.get_stats(self._hdr, self._deleted)
        if not valid:
            raise ValueError("invalid index state")
        return HnswStats(
            n_nodes=int(n_nodes),
            active_nodes=int(active),
            max_level=int(max_level),
            upper_used=int(upper_used),
            capacity=int(self._hdr[11]),
            dim=self.dim,
            m=self.m,
            metric=self.metric,
        )

    def save(self, path: str | Path) -> None:
        """Serialize the flat-array HNSW index to a compact binary file with SHA-256 checksum."""
        n = int(self._hdr[0])
        dim = int(self._hdr[3])
        m = int(self._hdr[4])
        m0 = int(self._hdr[5])
        upper_used = int(self._hdr[8])
        # Trim buffers to exact active size (n nodes, upper_used upper slots)
        hdr_copy = array("q", self._hdr)
        hdr_copy[9] = max(upper_used, 1)
        hdr_copy[10] = 0
        hdr_copy[11] = max(n, 1)

        cap_saved = int(hdr_copy[11])
        ucap_saved = int(hdr_copy[9])
        chunks = [
            _MAGIC,
            struct.pack("<qqq", self._ef_construction, self._ef_search, self._next_id),
            hdr_copy.tobytes(),
            self._vectors[: cap_saved * dim].tobytes(),
            self._inv_norms[:cap_saved].tobytes(),
            self._node_meta[: cap_saved * 4].tobytes(),
            bytes(self._deleted[:cap_saved]),
            self._links0[: cap_saved * m0].tobytes(),
            self._upper_links[: ucap_saved * (m + 1)].tobytes(),
        ]
        payload = b"".join(chunks)
        digest = hashlib.sha256(payload).digest()
        Path(path).write_bytes(payload + digest)

    @classmethod
    def load(cls, path: str | Path) -> HNSWIndex:
        """Load a binary HNSW index file saved by save() with full SHA-256 verification."""
        raw = Path(path).read_bytes()
        if len(raw) < len(_MAGIC) + 24 + 96 + 32:
            raise ValueError("truncated HNSW index file")
        payload, digest = raw[:-32], raw[-32:]
        if hashlib.sha256(payload).digest() != digest:
            raise ValueError("corrupted HNSW index file (SHA-256 checksum mismatch)")
        if payload[: len(_MAGIC)] != _MAGIC:
            raise ValueError("invalid HNSW file magic header")

        pos = len(_MAGIC)
        ef_c, ef_s, next_id = struct.unpack_from("<qqq", payload, pos)
        pos += 24

        hdr = array("q")
        hdr.frombytes(payload[pos : pos + 96])
        pos += 96
        dim, m, m0, metric_code = int(hdr[3]), int(hdr[4]), int(hdr[5]), int(hdr[6])
        ucap, cap = int(hdr[9]), int(hdr[11])
        if metric_code not in _METRIC_NAMES or dim <= 0 or m < 2 or m0 < m or cap <= 0 or ucap < 0:
            raise ValueError("corrupted HNSW header parameters")

        def _take_arr(typecode: str, count: int) -> array:
            nonlocal pos
            a = array(typecode)
            nbytes = count * a.itemsize
            if pos + nbytes > len(payload):
                raise ValueError("truncated HNSW payload buffer")
            a.frombytes(payload[pos : pos + nbytes])
            pos += nbytes
            return a

        vectors = _take_arr("f", cap * dim)
        inv_norms = _take_arr("f", cap)
        node_meta = _take_arr("q", cap * 4)
        if pos + cap > len(payload):
            raise ValueError("truncated HNSW deleted flags buffer")
        deleted = bytearray(payload[pos : pos + cap])
        pos += cap
        links0 = _take_arr("q", cap * m0)
        upper_links = _take_arr("q", ucap * (m + 1))
        if pos != len(payload):
            raise ValueError("unexpected trailing bytes in HNSW index file")

        obj = cls.__new__(cls)
        obj._hdr = hdr
        obj._vectors = vectors
        obj._inv_norms = inv_norms
        obj._node_meta = node_meta
        obj._deleted = deleted
        obj._links0 = links0
        obj._upper_links = upper_links
        obj._visited = array("q", [0]) * cap
        obj._ef_construction = int(ef_c)
        obj._ef_search = int(ef_s)
        obj._next_id = int(next_id)
        return obj


def pa_lib_dir() -> Path:
    """Return the directory containing hnsw-pa's pure Pa source files (`pa/`)."""
    here = Path(__file__).resolve().parent
    bundled = here / "_pa"
    if bundled.is_dir():
        return bundled
    return here.parent.parent / "pa"


def _pa_libs_dir() -> str:
    """Entry point for `pa_lang.libs` static imports (`from hnsw import ...`)."""
    return str(pa_lib_dir())
