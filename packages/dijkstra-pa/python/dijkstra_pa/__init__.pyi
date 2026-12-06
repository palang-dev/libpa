from __future__ import annotations

from array import array
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal, Sequence, overload

def _pa_libs_dir() -> str: ...
def pa_lib_dir() -> str: ...

def build_csr(
    num_nodes: int,
    src_edges: Sequence[int] | array,
    dst_edges: Sequence[int] | array,
    edge_weights: Sequence[float] | array,
    *,
    undirected: bool = False,
) -> tuple[array, array, array]: ...

@dataclass(frozen=True)
class SSSPResult:
    source: int
    distances: array
    parents: array
    expanded: int
    def path_to(self, target: int) -> list[int]: ...

@dataclass(frozen=True)
class MultiSourceResult:
    distances: array
    parents: array
    nearest_source: array
    expanded: int
    def path_to(self, target: int) -> list[int]: ...

class CSRGraph:
    def __init__(
        self,
        num_nodes: int,
        indptr: Sequence[int] | array,
        indices: Sequence[int] | array,
        weights: Sequence[float] | array,
        *,
        coords: tuple[Sequence[float] | array, Sequence[float] | array] | None = None,
    ) -> None: ...
    @classmethod
    def from_edge_arrays(
        cls,
        num_nodes: int,
        src_edges: Sequence[int] | array,
        dst_edges: Sequence[int] | array,
        edge_weights: Sequence[float] | array,
        *,
        undirected: bool = False,
        coords: tuple[Sequence[float] | array, Sequence[float] | array] | None = None,
    ) -> CSRGraph: ...
    @classmethod
    def from_edges(
        cls,
        num_nodes: int,
        edges: Iterable[tuple[int, int, float]],
        *,
        undirected: bool = False,
        coords: tuple[Sequence[float] | array, Sequence[float] | array] | None = None,
    ) -> CSRGraph: ...
    @property
    def num_nodes(self) -> int: ...
    @property
    def num_edges(self) -> int: ...
    @property
    def has_coords(self) -> bool: ...
    @property
    def indptr(self) -> memoryview: ...
    @property
    def indices(self) -> memoryview: ...
    @property
    def weights(self) -> memoryview: ...
    def set_coords(
        self,
        xs: Sequence[float] | array,
        ys: Sequence[float] | array,
    ) -> None: ...
    def shortest_distance(self, source: int, target: int) -> float: ...
    @overload
    def shortest_path(
        self, source: int, target: int, *, return_expanded: Literal[False] = False
    ) -> tuple[float, list[int]]: ...
    @overload
    def shortest_path(
        self, source: int, target: int, *, return_expanded: Literal[True]
    ) -> tuple[float, list[int], int]: ...
    @overload
    def astar(
        self,
        source: int,
        target: int,
        *,
        metric: Literal["euclidean", "haversine"] = "euclidean",
        scale: float = 1.0,
        return_expanded: Literal[False] = False,
    ) -> tuple[float, list[int]]: ...
    @overload
    def astar(
        self,
        source: int,
        target: int,
        *,
        metric: Literal["euclidean", "haversine"] = "euclidean",
        scale: float = 1.0,
        return_expanded: Literal[True],
    ) -> tuple[float, list[int], int]: ...
    def single_source_all(self, source: int) -> SSSPResult: ...
    def multi_source_all(self, sources: Sequence[int] | array) -> MultiSourceResult: ...
    def reachable_within(self, source: int, max_dist: float) -> list[tuple[int, float]]: ...
    def batch_shortest_distance(
        self,
        sources: Sequence[int] | array,
        targets: Sequence[int] | array,
    ) -> array: ...
    def batch_astar_distance(
        self,
        sources: Sequence[int] | array,
        targets: Sequence[int] | array,
        *,
        metric: Literal["euclidean", "haversine"] = "euclidean",
        scale: float = 1.0,
    ) -> array: ...
    def to_bytes(self) -> bytes: ...
    @classmethod
    def from_bytes(cls, data: bytes | bytearray | memoryview) -> CSRGraph: ...
    def save(self, path: str | Path) -> None: ...
    @classmethod
    def load(cls, path: str | Path) -> CSRGraph: ...
