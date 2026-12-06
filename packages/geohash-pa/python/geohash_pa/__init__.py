"""geohash-pa: Zero-dependency WGS84 Base32 Geohash encode/decode/neighbors compiled from Pa."""

from __future__ import annotations

from array import array
from pathlib import Path
from typing import NamedTuple, Sequence

from . import _native

__all__ = [
    "GeohashBox",
    "__version__",
    "decode",
    "decode_batch",
    "encode",
    "encode_batch",
    "encode_batch_bytes",
    "neighbor",
    "neighbors",
    "pa_lib_dir",
]

__version__ = "0.1.0"


class GeohashBox(NamedTuple):
    lat: float
    lon: float
    lat_err: float
    lon_err: float


def _as_f64(values: Sequence[float] | array) -> array:
    if isinstance(values, array) and values.typecode == "d":
        return values
    return array("d", values)


def _to_code_bytes(code: str | bytes | bytearray | memoryview) -> bytes | bytearray | memoryview:
    if isinstance(code, str):
        return code.encode("ascii")
    if isinstance(code, (bytes, bytearray, memoryview)):
        return code
    raise TypeError(f"expected str or bytes-like, got {type(code).__name__}")


def encode(lat: float, lon: float, precision: int = 9) -> str:
    """Encode WGS84 (lat, lon) into a Base32 geohash string of length precision (1..12)."""
    if not (1 <= precision <= 12):
        raise ValueError("precision must be in [1, 12]")
    out = bytearray(precision)
    n = int(_native.encode_into(float(lat), float(lon), int(precision), out))
    if n < 0:
        raise ValueError(f"invalid coordinates ({lat}, {lon}) or precision {precision}")
    return out.decode("ascii")


def decode(code: str | bytes | bytearray | memoryview) -> GeohashBox:
    """Decode a Base32 geohash into center (lat, lon) and half-extents (lat_err, lon_err)."""
    raw = _to_code_bytes(code)
    lat, lon, lat_err, lon_err, valid = _native.decode_bytes(raw)
    if not valid:
        raise ValueError(f"invalid geohash: {code!r}")
    return GeohashBox(float(lat), float(lon), float(lat_err), float(lon_err))


def neighbor(code: str | bytes | bytearray | memoryview, dlat: int, dlon: int) -> str:
    """Return adjacent geohash in direction (dlat, dlon) with each in {-1, 0, 1}."""
    raw = _to_code_bytes(code)
    out = bytearray(len(raw))
    n = int(_native.neighbor_into(raw, int(dlat), int(dlon), out))
    if n < 0:
        raise ValueError(f"invalid geohash or neighbor step ({dlat}, {dlon})")
    return out.decode("ascii")


def neighbors(code: str | bytes | bytearray | memoryview) -> dict[str, str]:
    """Return the 8 surrounding neighbor geohashes keyed by compass direction (n, ne, e, se, s, sw, w, nw)."""
    dirs = (
        ("n", 1, 0),
        ("ne", 1, 1),
        ("e", 0, 1),
        ("se", -1, 1),
        ("s", -1, 0),
        ("sw", -1, -1),
        ("w", 0, -1),
        ("nw", 1, -1),
    )
    out: dict[str, str] = {}
    for name, dl, dn in dirs:
        out[name] = neighbor(code, dl, dn)
    return out


def encode_batch_bytes(
    lats: Sequence[float] | array,
    lons: Sequence[float] | array,
    precision: int = 9,
    out_bytes: bytearray | None = None,
) -> bytearray:
    """Zero-copy batch geohash encode into a flat bytearray of length N * precision."""
    la = _as_f64(lats)
    lo = _as_f64(lons)
    if len(la) != len(lo):
        raise ValueError("lats and lons must have identical lengths")
    if not (1 <= precision <= 12):
        raise ValueError("precision must be in [1, 12]")
    out = out_bytes if out_bytes is not None else bytearray(len(la) * precision)
    n = int(_native.encode_batch_into(la, lo, int(precision), out))
    if n < 0:
        raise ValueError("invalid coordinates, precision, or out_bytes length")
    return out


def encode_batch(
    lats: Sequence[float] | array,
    lons: Sequence[float] | array,
    precision: int = 9,
) -> list[str]:
    """Batch encode (lats, lons) into a list of Base32 geohash strings."""
    raw = encode_batch_bytes(lats, lons, precision=precision)
    text = raw.decode("ascii")
    return [text[i : i + precision] for i in range(0, len(text), precision)]


def decode_batch(
    codes: bytes | bytearray | memoryview | Sequence[str],
    precision: int | None = None,
    out_lats: array | None = None,
    out_lons: array | None = None,
) -> tuple[array, array]:
    """Batch decode fixed-precision geohashes into (lats_array, lons_array)."""
    if isinstance(codes, (bytes, bytearray, memoryview)):
        if precision is None or not (1 <= precision <= 12):
            raise ValueError("precision in [1, 12] is required for flat byte buffers")
        if len(codes) % precision != 0:
            raise ValueError("codes byte length must be a multiple of precision")
        n_codes = len(codes) // precision
        buf: bytes | bytearray | memoryview = codes
    else:
        seq = list(codes)
        n_codes = len(seq)
        if n_codes == 0:
            return array("d"), array("d")
        p = precision if precision is not None else len(seq[0])
        if not (1 <= p <= 12) or any(len(s) != p for s in seq):
            raise ValueError("all geohashes in a batch must have identical precision in [1, 12]")
        precision = p
        buf = "".join(seq).encode("ascii")

    la = out_lats if out_lats is not None else array("d", [0.0]) * n_codes
    lo = out_lons if out_lons is not None else array("d", [0.0]) * n_codes
    n = int(_native.decode_batch_into(buf, n_codes, int(precision), la, lo))
    if n < 0:
        raise ValueError("invalid geohash bytes or mismatched output buffer lengths")
    return la, lo


def pa_lib_dir() -> Path:
    """Return the directory containing geohash-pa's pure Pa source files (`pa/`)."""
    here = Path(__file__).resolve().parent
    bundled = here / "_pa"
    if bundled.is_dir():
        return bundled
    return here.parent.parent / "pa"


def _pa_libs_dir() -> str:
    """Entry point for `pa_lang.libs` static imports (`from geohash import ...`)."""
    return str(pa_lib_dir())
