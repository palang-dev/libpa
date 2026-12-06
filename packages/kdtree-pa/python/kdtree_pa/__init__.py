"""kdtree_pa — Native LLVM-compiled flat-array 2D/3D spatial KD-Tree kernels."""
from __future__ import annotations

import array
import math
import threading
from collections.abc import Sequence
from pathlib import Path

from . import _native

__all__ = [
    "KDTree2D",
    "KDTree3D",
]

_TLS = threading.local()


def _scratch_f64() -> array.array:
    buf = getattr(_TLS, "f64", None)
    if buf is None:
        buf = array.array("d", (0.0,))
        _TLS.f64 = buf
    return buf


def _pa_libs_dir() -> str:
    """Entry point for `pa_lang.libs` so pure Pa projects can `from kdtree import ...` directly."""
    bundled = Path(__file__).resolve().parent / "_pa"
    if bundled.is_dir():
        return str(bundled)
    return str(Path(__file__).resolve().parents[2] / "pa")


def _to_f64_copy(data: Sequence[float] | array.array | memoryview) -> array.array:
    if isinstance(data, array.array) and data.typecode == "d":
        return array.array("d", data)
    return array.array("d", (float(x) for x in data))


def _as_f64_view(data: Sequence[float] | array.array | memoryview) -> array.array | memoryview:
    if isinstance(data, array.array) and data.typecode == "d":
        return data
    if isinstance(data, memoryview) and data.format == "d" and data.c_contiguous:
        return data
    return array.array("d", (float(x) for x in data))


class KDTree2D:
    """Flat-array 2D spatial KD-Tree with zero pointer chasing."""

    __slots__ = ("_xs", "_ys", "_idx", "_n")

    def __init__(
        self,
        xs: Sequence[float] | array.array | memoryview,
        ys: Sequence[float] | array.array | memoryview,
    ) -> None:
        self._xs = _to_f64_copy(xs)
        self._ys = _to_f64_copy(ys)
        n = len(self._xs)
        if len(self._ys) != n:
            raise ValueError("xs and ys must have the same length")
        self._idx = array.array("q", [0]) * n
        self._n = n
        if n > 0:
            rc = _native.build_2d_export(self._xs, self._ys, self._idx)
            if rc < 0:
                raise ValueError("invalid or non-finite 2D point coordinates")

    def __len__(self) -> int:
        return self._n

    @property
    def tree_buffers(self) -> tuple[array.array, array.array, array.array]:
        """Return internal contiguous `(xs, ys, idx)` arrays for zero-copy `loop-template` use."""
        return (self._xs, self._ys, self._idx)

    def query(self, x: float, y: float) -> tuple[int, float]:
        """Return `(original_index, euclidean_distance)` of the nearest neighbor."""
        if self._n == 0:
            raise ValueError("cannot query an empty KDTree2D")
        out_d2 = _scratch_f64()
        idx = _native.nearest_2d_export(self._xs, self._ys, self._idx, float(x), float(y), out_d2)
        if idx < 0:
            raise ValueError(f"invalid query point: ({x}, {y})")
        return (idx, math.sqrt(out_d2[0]))

    def query_batch(
        self,
        qx: Sequence[float] | array.array | memoryview,
        qy: Sequence[float] | array.array | memoryview,
        *,
        out_indices: array.array | memoryview | None = None,
        out_dists: array.array | memoryview | None = None,
    ) -> tuple[array.array | memoryview, array.array | memoryview]:
        """Zero-copy batch nearest-neighbor query."""
        if self._n == 0:
            raise ValueError("cannot query an empty KDTree2D")
        bx = _as_f64_view(qx)
        by = _as_f64_view(qy)
        m = len(bx)
        if len(by) != m:
            raise ValueError("qx and qy must have the same length")
        oi = out_indices if out_indices is not None else array.array("q", [0]) * m
        od = out_dists if out_dists is not None else array.array("d", [0.0]) * m
        if m == 0:
            return (oi, od)
        rc = _native.nearest_2d_batch_export(self._xs, self._ys, self._idx, bx, by, oi, od)
        if rc < 0:
            raise ValueError("invalid query coordinates or output buffer lengths")
        return (oi, od)

    def query_knn(self, x: float, y: float, k: int) -> tuple[list[int], list[float]]:
        """Return `(indices, euclidean_distances)` of up to `k` nearest neighbors sorted ascending."""
        if self._n == 0:
            raise ValueError("cannot query an empty KDTree2D")
        if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
            raise ValueError("k must be a positive integer")
        cap = min(k, self._n)
        oi = array.array("q", [0]) * cap
        od2 = array.array("d", [0.0]) * cap
        cnt = _native.knn_2d_export(self._xs, self._ys, self._idx, float(x), float(y), cap, oi, od2)
        if cnt < 0:
            raise ValueError(f"invalid kNN query: ({x}, {y}), k={k}")
        return (list(oi[:cnt]), [math.sqrt(od2[i]) for i in range(cnt)])

    def query_radius(self, x: float, y: float, radius: float) -> tuple[list[int], list[float]]:
        """Return `(indices, euclidean_distances)` for all points with distance <= radius."""
        r = float(radius)
        if not math.isfinite(r) or r < 0.0:
            raise ValueError(f"radius must be finite and >= 0, got {radius}")
        if self._n == 0:
            return ([], [])
        r2 = r * r
        cap = min(self._n, 64)
        oi = array.array("q", [0]) * cap
        od2 = array.array("d", [0.0]) * cap
        total = _native.radius_2d_export(self._xs, self._ys, self._idx, float(x), float(y), r2, oi, od2)
        if total < 0:
            raise ValueError(f"invalid radius query: ({x}, {y}), radius={radius}")
        if total > cap:
            oi = array.array("q", [0]) * total
            od2 = array.array("d", [0.0]) * total
            total = _native.radius_2d_export(self._xs, self._ys, self._idx, float(x), float(y), r2, oi, od2)
        return (list(oi[:total]), [math.sqrt(od2[i]) for i in range(total)])


class KDTree3D:
    """Flat-array 3D spatial KD-Tree with zero pointer chasing."""

    __slots__ = ("_xs", "_ys", "_zs", "_idx", "_n")

    def __init__(
        self,
        xs: Sequence[float] | array.array | memoryview,
        ys: Sequence[float] | array.array | memoryview,
        zs: Sequence[float] | array.array | memoryview,
    ) -> None:
        self._xs = _to_f64_copy(xs)
        self._ys = _to_f64_copy(ys)
        self._zs = _to_f64_copy(zs)
        n = len(self._xs)
        if len(self._ys) != n or len(self._zs) != n:
            raise ValueError("xs, ys, and zs must have the same length")
        self._idx = array.array("q", [0]) * n
        self._n = n
        if n > 0:
            rc = _native.build_3d_export(self._xs, self._ys, self._zs, self._idx)
            if rc < 0:
                raise ValueError("invalid or non-finite 3D point coordinates")

    def __len__(self) -> int:
        return self._n

    @property
    def tree_buffers(self) -> tuple[array.array, array.array, array.array, array.array]:
        """Return internal contiguous `(xs, ys, zs, idx)` arrays."""
        return (self._xs, self._ys, self._zs, self._idx)

    def query(self, x: float, y: float, z: float) -> tuple[int, float]:
        """Return `(original_index, euclidean_distance)` of the nearest neighbor."""
        if self._n == 0:
            raise ValueError("cannot query an empty KDTree3D")
        out_d2 = _scratch_f64()
        idx = _native.nearest_3d_export(
            self._xs, self._ys, self._zs, self._idx, float(x), float(y), float(z), out_d2
        )
        if idx < 0:
            raise ValueError(f"invalid query point: ({x}, {y}, {z})")
        return (idx, math.sqrt(out_d2[0]))

    def query_batch(
        self,
        qx: Sequence[float] | array.array | memoryview,
        qy: Sequence[float] | array.array | memoryview,
        qz: Sequence[float] | array.array | memoryview,
        *,
        out_indices: array.array | memoryview | None = None,
        out_dists: array.array | memoryview | None = None,
    ) -> tuple[array.array | memoryview, array.array | memoryview]:
        """Zero-copy batch nearest-neighbor query."""
        if self._n == 0:
            raise ValueError("cannot query an empty KDTree3D")
        bx = _as_f64_view(qx)
        by = _as_f64_view(qy)
        bz = _as_f64_view(qz)
        m = len(bx)
        if len(by) != m or len(bz) != m:
            raise ValueError("qx, qy, and qz must have the same length")
        oi = out_indices if out_indices is not None else array.array("q", [0]) * m
        od = out_dists if out_dists is not None else array.array("d", [0.0]) * m
        if m == 0:
            return (oi, od)
        rc = _native.nearest_3d_batch_export(
            self._xs, self._ys, self._zs, self._idx, bx, by, bz, oi, od
        )
        if rc < 0:
            raise ValueError("invalid query coordinates or output buffer lengths")
        return (oi, od)

    def query_knn(self, x: float, y: float, z: float, k: int) -> tuple[list[int], list[float]]:
        """Return `(indices, euclidean_distances)` of up to `k` nearest neighbors sorted ascending."""
        if self._n == 0:
            raise ValueError("cannot query an empty KDTree3D")
        if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
            raise ValueError("k must be a positive integer")
        cap = min(k, self._n)
        oi = array.array("q", [0]) * cap
        od2 = array.array("d", [0.0]) * cap
        cnt = _native.knn_3d_export(
            self._xs, self._ys, self._zs, self._idx, float(x), float(y), float(z), cap, oi, od2
        )
        if cnt < 0:
            raise ValueError(f"invalid kNN query: ({x}, {y}, {z}), k={k}")
        return (list(oi[:cnt]), [math.sqrt(od2[i]) for i in range(cnt)])

    def query_radius(self, x: float, y: float, z: float, radius: float) -> tuple[list[int], list[float]]:
        """Return `(indices, euclidean_distances)` for all points with distance <= radius."""
        r = float(radius)
        if not math.isfinite(r) or r < 0.0:
            raise ValueError(f"radius must be finite and >= 0, got {radius}")
        if self._n == 0:
            return ([], [])
        r2 = r * r
        cap = min(self._n, 64)
        oi = array.array("q", [0]) * cap
        od2 = array.array("d", [0.0]) * cap
        total = _native.radius_3d_export(
            self._xs, self._ys, self._zs, self._idx, float(x), float(y), float(z), r2, oi, od2
        )
        if total < 0:
            raise ValueError(f"invalid radius query: ({x}, {y}, {z}), radius={radius}")
        if total > cap:
            oi = array.array("q", [0]) * total
            od2 = array.array("d", [0.0]) * total
            total = _native.radius_3d_export(
                self._xs, self._ys, self._zs, self._idx, float(x), float(y), float(z), r2, oi, od2
            )
        return (list(oi[:total]), [math.sqrt(od2[i]) for i in range(total)])
