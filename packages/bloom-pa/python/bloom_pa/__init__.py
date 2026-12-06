"""bloom-pa: Zero-dependency Bloom Filter, HyperLogLog, and Count-Min Sketch compiled from Pa."""

from __future__ import annotations

import math
from array import array
from pathlib import Path
from typing import Iterable, NamedTuple, Sequence

from . import _native

__all__ = [
    "BloomFilter",
    "BloomStats",
    "CountMinSketch",
    "HyperLogLog",
    "__version__",
    "pa_lib_dir",
]

__version__ = "0.1.0"


class BloomStats(NamedTuple):
    set_bits: int
    total_bits: int
    fill_ratio: float


def _to_bytes(key: bytes | bytearray | memoryview | str) -> bytes:
    if isinstance(key, str):
        return key.encode("utf-8")
    if isinstance(key, bytes):
        return key
    if isinstance(key, (bytearray, memoryview)):
        return bytes(key)
    raise TypeError(f"expected bytes, bytearray, memoryview, or str, got {type(key).__name__}")


def _to_u8_buf(key: bytes | bytearray | memoryview | str) -> bytes | bytearray | memoryview:
    if isinstance(key, str):
        return key.encode("utf-8")
    if isinstance(key, (bytes, bytearray, memoryview)):
        return key
    raise TypeError(f"expected bytes, bytearray, memoryview, or str, got {type(key).__name__}")


def _pack_csr(keys: Iterable[bytes | bytearray | memoryview | str]) -> tuple[bytearray, array]:
    offsets = array("q", [0])
    buf = bytearray()
    for k in keys:
        buf.extend(_to_bytes(k))
        offsets.append(len(buf))
    return buf, offsets


class BloomFilter:
    """Contiguous byte-array Bloom filter backed by native Pa double hashing."""

    __slots__ = ("_bits", "_n_bits", "_n_hashes")

    def __init__(self, n_bits: int, n_hashes: int) -> None:
        if n_bits <= 0 or n_hashes <= 0:
            raise ValueError("n_bits and n_hashes must be positive")
        self._n_bits = int(n_bits)
        self._n_hashes = int(n_hashes)
        self._bits = bytearray((self._n_bits + 7) // 8)

    @classmethod
    def from_capacity(cls, capacity: int, false_positive_rate: float = 0.01) -> BloomFilter:
        if capacity <= 0 or not (0.0 < false_positive_rate < 1.0):
            raise ValueError("capacity must be > 0 and false_positive_rate in (0, 1)")
        m = max(8, int(math.ceil(-capacity * math.log(false_positive_rate) / (math.log(2.0) ** 2))))
        k = max(1, int(round((m / capacity) * math.log(2.0))))
        return cls(n_bits=m, n_hashes=k)

    @property
    def n_bits(self) -> int:
        return self._n_bits

    @property
    def n_hashes(self) -> int:
        return self._n_hashes

    @property
    def buffer(self) -> bytearray:
        return self._bits

    def add(self, key: bytes | bytearray | memoryview | str) -> None:
        rc = int(_native.bloom_add_export(self._bits, self._n_bits, self._n_hashes, _to_u8_buf(key)))
        if rc < 0:
            raise ValueError("invalid Bloom filter state")

    def __contains__(self, key: bytes | bytearray | memoryview | str) -> bool:
        rc = int(_native.bloom_contains_export(self._bits, self._n_bits, self._n_hashes, _to_u8_buf(key)))
        if rc < 0:
            raise ValueError("invalid Bloom filter state")
        return rc == 1

    def add_batch_buffers(self, keys: bytes | bytearray | memoryview, offsets: array) -> int:
        n = int(_native.bloom_add_batch_export(self._bits, self._n_bits, self._n_hashes, keys, offsets))
        if n < 0:
            raise ValueError("invalid CSR offsets")
        return n

    def add_batch(self, keys: Iterable[bytes | bytearray | memoryview | str]) -> int:
        buf, offsets = _pack_csr(keys)
        return self.add_batch_buffers(buf, offsets)

    def contains_batch_buffers(
        self,
        keys: bytes | bytearray | memoryview,
        offsets: array,
        out_flags: bytearray | None = None,
    ) -> bytearray:
        n_keys = len(offsets) - 1
        if n_keys < 0:
            raise ValueError("offsets must have length >= 1")
        out = out_flags if out_flags is not None else bytearray(n_keys)
        n = int(_native.bloom_contains_batch_export(self._bits, self._n_bits, self._n_hashes, keys, offsets, out))
        if n < 0:
            raise ValueError("invalid CSR offsets or out_flags length")
        return out

    def contains_batch(self, keys: Sequence[bytes | bytearray | memoryview | str]) -> list[bool]:
        buf, offsets = _pack_csr(keys)
        flags = self.contains_batch_buffers(buf, offsets)
        return [bool(f) for f in flags]

    def stats(self) -> BloomStats:
        set_bits, total_bits, fill_ratio, valid = _native.bloom_stats_export(self._bits, self._n_bits)
        if not valid:
            raise ValueError("invalid Bloom filter buffer")
        return BloomStats(int(set_bits), int(total_bits), float(fill_ratio))


class HyperLogLog:
    """HyperLogLog distinct-count estimator (precision p in [4, 16])."""

    __slots__ = ("_p", "_regs")

    def __init__(self, precision: int = 12) -> None:
        if not (4 <= precision <= 16):
            raise ValueError("precision must be in [4, 16]")
        self._p = int(precision)
        self._regs = bytearray(1 << self._p)

    @property
    def precision(self) -> int:
        return self._p

    @property
    def registers(self) -> bytearray:
        return self._regs

    def add(self, key: bytes | bytearray | memoryview | str) -> None:
        rc = int(_native.hll_add_export(self._regs, self._p, _to_u8_buf(key)))
        if rc < 0:
            raise ValueError("invalid HyperLogLog state")

    def add_batch_buffers(self, keys: bytes | bytearray | memoryview, offsets: array) -> int:
        n = int(_native.hll_add_batch_export(self._regs, self._p, keys, offsets))
        if n < 0:
            raise ValueError("invalid CSR offsets")
        return n

    def add_batch(self, keys: Iterable[bytes | bytearray | memoryview | str]) -> int:
        buf, offsets = _pack_csr(keys)
        return self.add_batch_buffers(buf, offsets)

    def count(self) -> float:
        est = float(_native.hll_count_export(self._regs, self._p))
        if est < 0.0:
            raise ValueError("invalid HyperLogLog state")
        return est


class CountMinSketch:
    """Count-Min Sketch frequency estimator backed by flat int64 counters."""

    __slots__ = ("_width", "_depth", "_table")

    def __init__(self, width: int = 1024, depth: int = 5) -> None:
        if width <= 0 or depth <= 0:
            raise ValueError("width and depth must be positive")
        self._width = int(width)
        self._depth = int(depth)
        self._table = array("q", [0]) * (self._width * self._depth)

    @property
    def width(self) -> int:
        return self._width

    @property
    def depth(self) -> int:
        return self._depth

    def add(self, key: bytes | bytearray | memoryview | str, count: int = 1) -> None:
        rc = int(_native.cms_add_export(self._table, self._width, self._depth, _to_u8_buf(key), int(count)))
        if rc < 0:
            raise ValueError("count must be non-negative")

    def add_batch_buffers(self, keys: bytes | bytearray | memoryview, offsets: array) -> int:
        n = int(_native.cms_add_batch_export(self._table, self._width, self._depth, keys, offsets))
        if n < 0:
            raise ValueError("invalid CSR offsets")
        return n

    def add_batch(self, keys: Iterable[bytes | bytearray | memoryview | str]) -> int:
        buf, offsets = _pack_csr(keys)
        return self.add_batch_buffers(buf, offsets)

    def estimate(self, key: bytes | bytearray | memoryview | str) -> int:
        est = int(_native.cms_estimate_export(self._table, self._width, self._depth, _to_u8_buf(key)))
        if est < 0:
            raise ValueError("invalid Count-Min Sketch state")
        return est


def pa_lib_dir() -> Path:
    """Return the directory containing bloom-pa's pure Pa source files (`pa/`)."""
    here = Path(__file__).resolve().parent
    bundled = here / "_pa"
    if bundled.is_dir():
        return bundled
    return here.parent.parent / "pa"


def _pa_libs_dir() -> str:
    """Entry point for `pa_lang.libs` static imports (`from bloom import ...`)."""
    return str(pa_lib_dir())
