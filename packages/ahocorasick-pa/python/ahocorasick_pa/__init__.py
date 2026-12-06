"""ahocorasick-pa: Zero-dependency flat-array Aho-Corasick multi-pattern matcher compiled from Pa."""

from __future__ import annotations

from array import array
from pathlib import Path
from typing import Iterable, NamedTuple, Sequence

from . import _native

__all__ = [
    "Automaton",
    "Match",
    "__version__",
    "pa_lib_dir",
]

__version__ = "0.1.0"


class Match(NamedTuple):
    start: int
    end: int
    pattern_id: int


def _to_bytes(item: bytes | bytearray | memoryview | str) -> bytes:
    if isinstance(item, str):
        return item.encode("utf-8")
    if isinstance(item, bytes):
        return item
    if isinstance(item, (bytearray, memoryview)):
        return bytes(item)
    raise TypeError(f"expected bytes, bytearray, memoryview, or str, got {type(item).__name__}")


def _to_u8_buf(data: bytes | bytearray | memoryview | str) -> bytes | bytearray | memoryview:
    if isinstance(data, str):
        return data.encode("utf-8")
    if isinstance(data, (bytes, bytearray, memoryview)):
        return data
    raise TypeError(f"expected bytes, bytearray, memoryview, or str, got {type(data).__name__}")


class Automaton:
    """Compiled flat-array Aho-Corasick DFA over byte patterns."""

    __slots__ = (
        "_next_table",
        "_out_count",
        "_out_head",
        "_out_pat",
        "_out_len",
        "_out_link",
        "_n_states",
        "_n_patterns",
    )

    def __init__(self, patterns: Iterable[bytes | bytearray | memoryview | str]) -> None:
        raw_pats = [_to_bytes(p) for p in patterns]
        if not raw_pats:
            raise ValueError("patterns must be non-empty")
        offsets = array("q", [0])
        buf = bytearray()
        for p in raw_pats:
            if not p:
                raise ValueError("empty patterns are not supported")
            buf.extend(p)
            offsets.append(len(buf))

        n_patterns = len(raw_pats)
        max_states = len(buf) + 1
        next_table = array("q", [0]) * (max_states * 256)
        out_count = array("q", [0]) * max_states
        out_head = array("q", [-1]) * max_states
        out_pat = array("q", [0]) * n_patterns
        out_len = array("q", [0]) * n_patterns
        out_link = array("q", [-1]) * n_patterns

        n_states = int(
            _native.build_automaton(
                buf, offsets, next_table, out_count, out_head, out_pat, out_len, out_link
            )
        )
        if n_states <= 0:
            raise ValueError("failed to build Aho-Corasick automaton")

        self._next_table = next_table[: n_states * 256]
        self._out_count = out_count[:n_states]
        self._out_head = out_head[:n_states]
        self._out_pat = out_pat
        self._out_len = out_len
        self._out_link = out_link
        self._n_states = n_states
        self._n_patterns = n_patterns

    @property
    def n_states(self) -> int:
        return self._n_states

    @property
    def n_patterns(self) -> int:
        return self._n_patterns

    def count(self, text: bytes | bytearray | memoryview | str) -> int:
        buf = _to_u8_buf(text)
        res = int(_native.count_matches(buf, self._next_table, self._out_count, self._n_states))
        if res < 0:
            raise ValueError("invalid automaton or text buffer")
        return res

    def find_first(self, text: bytes | bytearray | memoryview | str) -> Match | None:
        buf = _to_u8_buf(text)
        start, end, pid, found = _native.find_first(
            buf, self._next_table, self._out_head, self._out_pat, self._out_len, self._n_states
        )
        if not found:
            return None
        return Match(int(start), int(end), int(pid))

    def find_all(self, text: bytes | bytearray | memoryview | str) -> list[Match]:
        buf = _to_u8_buf(text)
        total = int(_native.count_matches(buf, self._next_table, self._out_count, self._n_states))
        if total < 0:
            raise ValueError("invalid automaton or text buffer")
        if total == 0:
            return []
        starts = array("q", [0]) * total
        ends = array("q", [0]) * total
        pids = array("q", [0]) * total
        got = int(
            _native.find_all_into(
                buf,
                self._next_table,
                self._out_head,
                self._out_pat,
                self._out_len,
                self._out_link,
                self._n_states,
                starts,
                ends,
                pids,
            )
        )
        if got < 0:
            raise ValueError("failed to extract Aho-Corasick matches")
        return [Match(starts[i], ends[i], pids[i]) for i in range(got)]

    def count_batch_buffers(
        self,
        corpus: bytes | bytearray | memoryview,
        doc_offsets: array,
        out_counts: array | None = None,
    ) -> array:
        n_docs = len(doc_offsets) - 1
        if n_docs < 0:
            raise ValueError("doc_offsets must contain at least 1 entry")
        out = out_counts if out_counts is not None else array("q", [0]) * n_docs
        n = int(
            _native.count_batch_into(
                corpus, doc_offsets, self._next_table, self._out_count, self._n_states, out
            )
        )
        if n < 0:
            raise ValueError("invalid CSR doc_offsets or mismatched out_counts buffer")
        return out

    def count_batch(self, docs: Sequence[bytes | bytearray | memoryview | str]) -> list[int]:
        offsets = array("q", [0])
        corpus = bytearray()
        for doc in docs:
            b = _to_bytes(doc)
            corpus.extend(b)
            offsets.append(len(corpus))
        return list(self.count_batch_buffers(corpus, offsets))


def pa_lib_dir() -> Path:
    """Return the directory containing ahocorasick-pa's pure Pa source files (`pa/`)."""
    here = Path(__file__).resolve().parent
    bundled = here / "_pa"
    if bundled.is_dir():
        return bundled
    return here.parent.parent / "pa"


def _pa_libs_dir() -> str:
    """Entry point for `pa_lang.libs` static imports (`from ahocorasick import ...`)."""
    return str(pa_lib_dir())
