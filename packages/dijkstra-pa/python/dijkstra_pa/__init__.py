"""Fast zero-dependency CSR graph shortest-path engine backed by Pa + LLVM."""
from __future__ import annotations

from array import array
from dataclasses import dataclass
import math
from pathlib import Path
import struct
import sys
from typing import Iterable, Literal, Sequence

from . import _native

__all__ = [
    "CSRGraph",
    "SSSPResult",
    "MultiSourceResult",
    "build_csr",
    "pa_lib_dir",
    "_pa_libs_dir",
]

_MAGIC = b"PADJ0001"
_HEADER_FMT = "<8sIIQQ"
_HEADER_SIZE = struct.calcsize(_HEADER_FMT)
_FLAG_HAS_COORDS = 1
_FORMAT_VERSION = 1
_METRIC_MAP: dict[str, int] = {"euclidean": 0, "haversine": 1}


def _pa_libs_dir() -> str:
    """Return the directory containing bundled pure-Pa sources (pa_lang.libs entry point)."""
    pkg_dir = Path(__file__).resolve().parent
    bundled = pkg_dir / "_pa"
    if bundled.is_dir():
        return str(bundled)
    dev_pa = pkg_dir.parent.parent / "pa"
    if dev_pa.is_dir():
        return str(dev_pa)
    return str(pkg_dir)


def pa_lib_dir() -> str:
    """Public alias for ``_pa_libs_dir``."""
    return _pa_libs_dir()


def _as_i64_array(values: Sequence[int] | array) -> array:
    if isinstance(values, array) and values.typecode == "q":
        return array("q", values)
    return array("q", values)


def _as_f64_array(values: Sequence[float] | array) -> array:
    if isinstance(values, array) and values.typecode == "d":
        return array("d", values)
    return array("d", values)


def _to_le_bytes(arr: array) -> bytes:
    if sys.byteorder == "little":
        return arr.tobytes()
    cp = array(arr.typecode, arr)
    cp.byteswap()
    return cp.tobytes()


def _from_le_bytes(typecode: str, raw: memoryview) -> array:
    arr = array(typecode)
    arr.frombytes(raw)
    if sys.byteorder != "little":
        arr.byteswap()
    return arr


def _resolve_metric(metric: str) -> int:
    if metric not in _METRIC_MAP:
        raise ValueError(f"Unsupported heuristic metric {metric!r}; expected 'euclidean' or 'haversine'")
    return _METRIC_MAP[metric]


def _reconstruct_from_parents(parents: array, source: int, target: int) -> list[int]:
    n = len(parents)
    if target < 0 or target >= n:
        raise ValueError(f"target {target} out of range [0, {n})")
    if target == source:
        return [source]
    if parents[target] < 0:
        return []
    path: list[int] = []
    cur = target
    steps = 0
    while cur >= 0 and steps <= n:
        path.append(cur)
        if cur == source:
            path.reverse()
            return path
        cur = parents[cur]
        steps += 1
    return []


@dataclass(frozen=True)
class SSSPResult:
    """Single-source all-targets shortest-path result."""

    source: int
    distances: array
    parents: array
    expanded: int

    def path_to(self, target: int) -> list[int]:
        """Reconstruct shortest path from ``self.source`` to ``target`` (empty if unreachable)."""
        if target < 0 or target >= len(self.distances):
            raise ValueError(f"target {target} out of range [0, {len(self.distances)})")
        if math.isinf(self.distances[target]):
            return []
        return _reconstruct_from_parents(self.parents, self.source, target)


@dataclass(frozen=True)
class MultiSourceResult:
    """Multi-source Voronoi shortest-path result."""

    distances: array
    parents: array
    nearest_source: array
    expanded: int

    def path_to(self, target: int) -> list[int]:
        """Reconstruct shortest path from ``nearest_source[target]`` to ``target``."""
        if target < 0 or target >= len(self.distances):
            raise ValueError(f"target {target} out of range [0, {len(self.distances)})")
        if math.isinf(self.distances[target]):
            return []
        src = int(self.nearest_source[target])
        if src < 0:
            return []
        return _reconstruct_from_parents(self.parents, src, target)


def build_csr(
    num_nodes: int,
    src_edges: Sequence[int] | array,
    dst_edges: Sequence[int] | array,
    edge_weights: Sequence[float] | array,
    *,
    undirected: bool = False,
) -> tuple[array, array, array]:
    """Build validated CSR arrays ``(indptr, indices, weights)`` in native O(V + E) time."""
    if num_nodes < 0:
        raise ValueError("num_nodes must be >= 0")
    s_arr = src_edges if (isinstance(src_edges, array) and src_edges.typecode == "q") else array("q", src_edges)
    d_arr = dst_edges if (isinstance(dst_edges, array) and dst_edges.typecode == "q") else array("q", dst_edges)
    w_arr = edge_weights if (isinstance(edge_weights, array) and edge_weights.typecode == "d") else array("d", edge_weights)
    m = len(s_arr)
    if len(d_arr) != m or len(w_arr) != m:
        raise ValueError("src_edges, dst_edges, and edge_weights must have equal length")
    total = m * 2 if undirected else m
    out_indptr = array("q", [0]) * (num_nodes + 1)
    out_indices = array("q", [0]) * total
    out_weights = array("d", [0.0]) * total
    rc = _native.build_csr_native(
        num_nodes,
        s_arr,
        d_arr,
        w_arr,
        1 if undirected else 0,
        out_indptr,
        out_indices,
        out_weights,
    )
    if rc < 0:
        raise ValueError(f"Invalid edge list for CSR build (error code {rc})")
    return out_indptr, out_indices, out_weights


class CSRGraph:
    """Zero-dependency compressed sparse row (CSR) graph with O(1)-reset native routing."""

    def __init__(
        self,
        num_nodes: int,
        indptr: Sequence[int] | array,
        indices: Sequence[int] | array,
        weights: Sequence[float] | array,
        *,
        coords: tuple[Sequence[float] | array, Sequence[float] | array] | None = None,
    ) -> None:
        if num_nodes < 0:
            raise ValueError("num_nodes must be >= 0")
        indptr_arr = _as_i64_array(indptr)
        indices_arr = _as_i64_array(indices)
        weights_arr = _as_f64_array(weights)
        rc = _native.validate_csr_native(indptr_arr, indices_arr, weights_arr, num_nodes)
        if rc != 0:
            raise ValueError(f"Invalid CSR graph structure (error code {rc})")
        self._num_nodes = int(num_nodes)
        self._indptr = indptr_arr
        self._indices = indices_arr
        self._weights = weights_arr
        self._xs: array | None = None
        self._ys: array | None = None
        # Reusable O(V) scratch buffers with O(1) generation-tag reset
        self._dist = array("d", [0.0]) * self._num_nodes
        self._parent = array("q", [-1]) * self._num_nodes
        self._seen = array("q", [0]) * self._num_nodes
        self._heap_node = array("q", [0]) * self._num_nodes
        self._heap_prio = array("d", [0.0]) * self._num_nodes
        self._heap_pos = array("q", [-1]) * self._num_nodes
        self._path_buf = array("q", [0]) * self._num_nodes
        self._empty_path = array("q")
        self._gen = 0
        if coords is not None:
            self.set_coords(coords[0], coords[1])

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
    ) -> CSRGraph:
        """Construct a CSRGraph from parallel edge arrays in native O(V + E) time."""
        indptr, indices, weights = build_csr(
            num_nodes, src_edges, dst_edges, edge_weights, undirected=undirected
        )
        return cls(num_nodes, indptr, indices, weights, coords=coords)

    @classmethod
    def from_edges(
        cls,
        num_nodes: int,
        edges: Iterable[tuple[int, int, float]],
        *,
        undirected: bool = False,
        coords: tuple[Sequence[float] | array, Sequence[float] | array] | None = None,
    ) -> CSRGraph:
        """Construct a CSRGraph from an iterable of ``(u, v, weight)`` tuples."""
        srcs = array("q")
        dsts = array("q")
        ws = array("d")
        for u, v, w in edges:
            srcs.append(u)
            dsts.append(v)
            ws.append(w)
        return cls.from_edge_arrays(
            num_nodes, srcs, dsts, ws, undirected=undirected, coords=coords
        )

    @property
    def num_nodes(self) -> int:
        return self._num_nodes

    @property
    def num_edges(self) -> int:
        return len(self._indices)

    @property
    def has_coords(self) -> bool:
        return self._xs is not None and self._ys is not None

    @property
    def indptr(self) -> memoryview:
        return memoryview(self._indptr).toreadonly()

    @property
    def indices(self) -> memoryview:
        return memoryview(self._indices).toreadonly()

    @property
    def weights(self) -> memoryview:
        return memoryview(self._weights).toreadonly()

    def set_coords(
        self,
        xs: Sequence[float] | array,
        ys: Sequence[float] | array,
    ) -> None:
        """Attach finite node coordinates ``(xs, ys)`` for A* (Euclidean x/y or Haversine lat/lon)."""
        xs_arr = _as_f64_array(xs)
        ys_arr = _as_f64_array(ys)
        if len(xs_arr) != self._num_nodes or len(ys_arr) != self._num_nodes:
            raise ValueError("xs and ys length must equal num_nodes")
        rc = _native.validate_coords_native(xs_arr, ys_arr, self._num_nodes, 0, 1.0)
        if rc != 0:
            raise ValueError(f"Invalid node coordinates (error code {rc})")
        self._xs = xs_arr
        self._ys = ys_arr

    def _next_gen(self) -> int:
        if self._gen < 2_000_000_000:
            self._gen += 1
            return self._gen
        for i in range(self._num_nodes):
            self._seen[i] = 0
        self._gen = 1
        return 1

    def shortest_distance(self, source: int, target: int) -> float:
        """Compute point-to-point shortest distance (``math.inf`` if unreachable)."""
        gen = self._next_gen()
        dist, _plen, _exp = _native.dijkstra_p2p_native(
            self._indptr,
            self._indices,
            self._weights,
            self._num_nodes,
            source,
            target,
            gen,
            self._dist,
            self._parent,
            self._seen,
            self._heap_node,
            self._heap_prio,
            self._heap_pos,
            self._empty_path,
            0,
        )
        if dist == -2.0:
            raise ValueError(f"Invalid source={source} or target={target} for num_nodes={self._num_nodes}")
        return math.inf if dist < 0.0 else float(dist)

    def shortest_path(
        self,
        source: int,
        target: int,
        *,
        return_expanded: bool = False,
    ) -> tuple[float, list[int]] | tuple[float, list[int], int]:
        """Compute point-to-point shortest distance and vertex path."""
        gen = self._next_gen()
        dist, plen, expanded = _native.dijkstra_p2p_native(
            self._indptr,
            self._indices,
            self._weights,
            self._num_nodes,
            source,
            target,
            gen,
            self._dist,
            self._parent,
            self._seen,
            self._heap_node,
            self._heap_prio,
            self._heap_pos,
            self._path_buf,
            0,
        )
        if dist == -2.0:
            raise ValueError(f"Invalid source={source} or target={target} for num_nodes={self._num_nodes}")
        if dist < 0.0:
            out_dist = math.inf
            path: list[int] = []
        else:
            out_dist = float(dist)
            path = self._path_buf[:plen].tolist()
        if return_expanded:
            return out_dist, path, int(expanded)
        return out_dist, path

    def astar(
        self,
        source: int,
        target: int,
        *,
        metric: Literal["euclidean", "haversine"] = "euclidean",
        scale: float = 1.0,
        return_expanded: bool = False,
    ) -> tuple[float, list[int]] | tuple[float, list[int], int]:
        """Compute point-to-point A* shortest path using attached node coordinates."""
        if self._xs is None or self._ys is None:
            raise ValueError("Node coordinates are required for A*; call set_coords(xs, ys) first")
        metric_id = _resolve_metric(metric)
        if not math.isfinite(scale) or scale < 0.0:
            raise ValueError("scale must be finite and >= 0.0")
        gen = self._next_gen()
        dist, plen, expanded = _native.astar_p2p_native(
            self._indptr,
            self._indices,
            self._weights,
            self._num_nodes,
            self._xs,
            self._ys,
            metric_id,
            scale,
            source,
            target,
            gen,
            self._dist,
            self._parent,
            self._seen,
            self._heap_node,
            self._heap_prio,
            self._heap_pos,
            self._path_buf,
            0,
        )
        if dist == -2.0:
            raise ValueError(f"Invalid source={source} or target={target} for num_nodes={self._num_nodes}")
        if dist < 0.0:
            out_dist = math.inf
            path: list[int] = []
        else:
            out_dist = float(dist)
            path = self._path_buf[:plen].tolist()
        if return_expanded:
            return out_dist, path, int(expanded)
        return out_dist, path

    def single_source_all(self, source: int) -> SSSPResult:
        """Compute shortest distances and parent tree from ``source`` to all nodes."""
        gen = self._next_gen()
        expanded = _native.dijkstra_sssp_native(
            self._indptr,
            self._indices,
            self._weights,
            self._num_nodes,
            source,
            gen,
            self._dist,
            self._parent,
            self._seen,
            self._heap_node,
            self._heap_prio,
            self._heap_pos,
            0,
        )
        if expanded < 0:
            raise ValueError(f"Invalid source={source} for num_nodes={self._num_nodes}")
        dists = array("d", (math.inf if d < 0.0 else d for d in self._dist))
        parents = array("q", self._parent)
        return SSSPResult(source=source, distances=dists, parents=parents, expanded=int(expanded))

    def multi_source_all(self, sources: Sequence[int] | array) -> MultiSourceResult:
        """Compute simultaneous multi-source shortest distances and nearest-source Voronoi partition."""
        src_arr = sources if (isinstance(sources, array) and sources.typecode == "q") else array("q", sources)
        nearest = array("q", [-1]) * self._num_nodes
        gen = self._next_gen()
        expanded = _native.dijkstra_multi_source_native(
            self._indptr,
            self._indices,
            self._weights,
            self._num_nodes,
            src_arr,
            gen,
            self._dist,
            self._parent,
            self._seen,
            self._heap_node,
            self._heap_prio,
            self._heap_pos,
            nearest,
            0,
        )
        if expanded < 0:
            raise ValueError(f"Invalid multi-source query (error code {expanded})")
        dists = array("d", (math.inf if d < 0.0 else d for d in self._dist))
        parents = array("q", self._parent)
        return MultiSourceResult(
            distances=dists,
            parents=parents,
            nearest_source=nearest,
            expanded=int(expanded),
        )

    def reachable_within(self, source: int, max_dist: float) -> list[tuple[int, float]]:
        """Return all ``(node, distance)`` pairs with ``dist(source, node) <= max_dist``, sorted by distance."""
        if not math.isfinite(max_dist) or max_dist < 0.0:
            raise ValueError("max_dist must be finite and >= 0.0")
        out_nodes = array("q", [0]) * self._num_nodes
        out_dists = array("d", [0.0]) * self._num_nodes
        gen = self._next_gen()
        count = _native.dijkstra_reachable_native(
            self._indptr,
            self._indices,
            self._weights,
            self._num_nodes,
            source,
            max_dist,
            gen,
            self._dist,
            self._parent,
            self._seen,
            self._heap_node,
            self._heap_prio,
            self._heap_pos,
            out_nodes,
            out_dists,
            0,
        )
        if count < 0:
            raise ValueError(f"Invalid source={source} or max_dist={max_dist}")
        return [(int(out_nodes[i]), float(out_dists[i])) for i in range(count)]

    def batch_shortest_distance(
        self,
        sources: Sequence[int] | array,
        targets: Sequence[int] | array,
    ) -> array:
        """Compute shortest distances for a batch of ``(source, target)`` pairs in one native call."""
        s_arr = sources if (isinstance(sources, array) and sources.typecode == "q") else array("q", sources)
        t_arr = targets if (isinstance(targets, array) and targets.typecode == "q") else array("q", targets)
        if len(s_arr) != len(t_arr):
            raise ValueError("sources and targets must have equal length")
        out_dists = array("d", [0.0]) * len(s_arr)
        new_gen = _native.batch_dijkstra_native(
            self._indptr,
            self._indices,
            self._weights,
            self._num_nodes,
            s_arr,
            t_arr,
            self._gen,
            self._dist,
            self._parent,
            self._seen,
            self._heap_node,
            self._heap_prio,
            self._heap_pos,
            out_dists,
            0,
        )
        if new_gen < 0:
            raise ValueError(f"Invalid batch_shortest_distance query (error code {new_gen})")
        self._gen = int(new_gen)
        for i in range(len(out_dists)):
            if out_dists[i] < 0.0:
                out_dists[i] = math.inf
        return out_dists

    def batch_astar_distance(
        self,
        sources: Sequence[int] | array,
        targets: Sequence[int] | array,
        *,
        metric: Literal["euclidean", "haversine"] = "euclidean",
        scale: float = 1.0,
    ) -> array:
        """Compute A* shortest distances for a batch of ``(source, target)`` pairs in one native call."""
        if self._xs is None or self._ys is None:
            raise ValueError("Node coordinates are required for A*; call set_coords(xs, ys) first")
        metric_id = _resolve_metric(metric)
        if not math.isfinite(scale) or scale < 0.0:
            raise ValueError("scale must be finite and >= 0.0")
        s_arr = sources if (isinstance(sources, array) and sources.typecode == "q") else array("q", sources)
        t_arr = targets if (isinstance(targets, array) and targets.typecode == "q") else array("q", targets)
        if len(s_arr) != len(t_arr):
            raise ValueError("sources and targets must have equal length")
        out_dists = array("d", [0.0]) * len(s_arr)
        new_gen = _native.batch_astar_native(
            self._indptr,
            self._indices,
            self._weights,
            self._num_nodes,
            self._xs,
            self._ys,
            metric_id,
            scale,
            s_arr,
            t_arr,
            self._gen,
            self._dist,
            self._parent,
            self._seen,
            self._heap_node,
            self._heap_prio,
            self._heap_pos,
            out_dists,
            0,
        )
        if new_gen < 0:
            raise ValueError(f"Invalid batch_astar_distance query (error code {new_gen})")
        self._gen = int(new_gen)
        for i in range(len(out_dists)):
            if out_dists[i] < 0.0:
                out_dists[i] = math.inf
        return out_dists

    def to_bytes(self) -> bytes:
        """Serialize graph (and optional coordinates) to a compact portable little-endian binary blob."""
        flags = _FLAG_HAS_COORDS if self.has_coords else 0
        header = struct.pack(
            _HEADER_FMT,
            _MAGIC,
            _FORMAT_VERSION,
            flags,
            self._num_nodes,
            len(self._indices),
        )
        chunks = [
            header,
            _to_le_bytes(self._indptr),
            _to_le_bytes(self._indices),
            _to_le_bytes(self._weights),
        ]
        if self._xs is not None and self._ys is not None:
            chunks.append(_to_le_bytes(self._xs))
            chunks.append(_to_le_bytes(self._ys))
        return b"".join(chunks)

    @classmethod
    def from_bytes(cls, data: bytes | bytearray | memoryview) -> CSRGraph:
        """Deserialize and validate a CSRGraph from bytes produced by ``to_bytes()``."""
        mv = memoryview(data)
        if len(mv) < _HEADER_SIZE:
            raise ValueError("Truncated CSRGraph binary payload (header incomplete)")
        magic, version, flags, num_nodes, num_edges = struct.unpack_from(_HEADER_FMT, mv, 0)
        if magic != _MAGIC:
            raise ValueError("Invalid CSRGraph binary magic header")
        if version != _FORMAT_VERSION:
            raise ValueError(f"Unsupported CSRGraph format version {version}")
        if flags & ~_FLAG_HAS_COORDS:
            raise ValueError(f"Unsupported CSRGraph flags {flags}")
        has_coords = bool(flags & _FLAG_HAS_COORDS)
        indptr_bytes = (num_nodes + 1) * 8
        indices_bytes = num_edges * 8
        weights_bytes = num_edges * 8
        coords_bytes = num_nodes * 8 * 2 if has_coords else 0
        expected = _HEADER_SIZE + indptr_bytes + indices_bytes + weights_bytes + coords_bytes
        if len(mv) != expected:
            raise ValueError(
                f"Corrupt CSRGraph payload size: expected {expected} bytes, got {len(mv)}"
            )
        off = _HEADER_SIZE
        indptr = _from_le_bytes("q", mv[off : off + indptr_bytes])
        off += indptr_bytes
        indices = _from_le_bytes("q", mv[off : off + indices_bytes])
        off += indices_bytes
        weights = _from_le_bytes("d", mv[off : off + weights_bytes])
        off += weights_bytes
        coords: tuple[array, array] | None = None
        if has_coords:
            xs = _from_le_bytes("d", mv[off : off + num_nodes * 8])
            off += num_nodes * 8
            ys = _from_le_bytes("d", mv[off : off + num_nodes * 8])
            coords = (xs, ys)
        return cls(num_nodes, indptr, indices, weights, coords=coords)

    def save(self, path: str | Path) -> None:
        """Write binary CSRGraph to ``path``."""
        Path(path).write_bytes(self.to_bytes())

    @classmethod
    def load(cls, path: str | Path) -> CSRGraph:
        """Load and validate a binary CSRGraph from ``path``."""
        return cls.from_bytes(Path(path).read_bytes())
