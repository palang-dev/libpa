from array import array
from pathlib import Path
from typing import NamedTuple, Sequence

__version__: str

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

class HNSWIndex:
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
    ) -> None: ...
    @property
    def dim(self) -> int: ...
    @property
    def m(self) -> int: ...
    @property
    def metric(self) -> str: ...
    @property
    def ef_search(self) -> int: ...
    @ef_search.setter
    def ef_search(self, value: int) -> None: ...
    def __len__(self) -> int: ...
    def add(self, vector: Sequence[float] | array, id: int | None = None) -> int: ...
    def add_batch(
        self,
        vectors: Sequence[Sequence[float]] | array,
        ids: Sequence[int] | array | None = None,
    ) -> list[int]: ...
    def search(
        self,
        query: Sequence[float] | array,
        k: int = 10,
        ef_search: int | None = None,
    ) -> list[SearchHit]: ...
    def search_batch_buffers(
        self,
        queries: array,
        n_queries: int,
        k: int = 10,
        ef_search: int | None = None,
        out_ids: array | None = None,
        out_dists: array | None = None,
        out_counts: array | None = None,
    ) -> tuple[array, array, array]: ...
    def search_batch(
        self,
        queries: Sequence[Sequence[float]] | array,
        k: int = 10,
        ef_search: int | None = None,
    ) -> list[list[SearchHit]]: ...
    def mark_deleted(self, id: int) -> bool: ...
    def stats(self) -> HnswStats: ...
    def save(self, path: str | Path) -> None: ...
    @classmethod
    def load(cls, path: str | Path) -> HNSWIndex: ...

def pa_lib_dir() -> Path: ...
