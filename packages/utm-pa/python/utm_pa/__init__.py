"""utm_pa — Native LLVM-compiled WGS84 Transverse Mercator (UTM) projection kernels."""
from __future__ import annotations

import array
import math
import threading
from collections.abc import Sequence
from pathlib import Path

from . import _native

__all__ = [
    "ZONE_LETTERS",
    "latlon_to_zone_number",
    "latlon_to_zone_letter",
    "from_latlon",
    "to_latlon",
    "from_latlon_batch",
    "to_latlon_batch",
]

ZONE_LETTERS = "CDEFGHJKLMNPQRSTUVWX"
_TLS = threading.local()


def _scratch_pair() -> array.array:
    buf = getattr(_TLS, "pair", None)
    if buf is None:
        buf = array.array("d", (0.0, 0.0))
        _TLS.pair = buf
    return buf


def _pa_libs_dir() -> str:
    """Entry point for `pa_lang.libs` so pure Pa projects can `from utm import ...` directly."""
    bundled = Path(__file__).resolve().parent / "_pa"
    if bundled.is_dir():
        return str(bundled)
    return str(Path(__file__).resolve().parents[2] / "pa")


def _as_f64_buffer(data: Sequence[float] | memoryview | array.array) -> array.array | memoryview:
    if isinstance(data, array.array) and data.typecode == "d":
        return data
    if isinstance(data, memoryview) and data.format == "d" and data.c_contiguous:
        return data
    if hasattr(data, "__array_interface__") or hasattr(data, "__buffer__"):
        try:
            mv = memoryview(data)  # type: ignore[arg-type]
            if mv.format == "d" and mv.ndim == 1 and mv.c_contiguous:
                return mv
        except TypeError:
            pass
    return array.array("d", (float(x) for x in data))


def _as_i64_buffer(data: Sequence[int] | memoryview | array.array) -> array.array | memoryview:
    if isinstance(data, array.array) and data.typecode == "q":
        return data
    if isinstance(data, memoryview) and data.format == "q" and data.c_contiguous:
        return data
    return array.array("q", (int(x) for x in data))


def _as_u8_buffer(data: Sequence[bool | int] | bytes | bytearray | memoryview | array.array):
    if isinstance(data, (bytes, bytearray)):
        return data
    if isinstance(data, array.array) and data.typecode == "B":
        return data
    if isinstance(data, memoryview) and data.format == "B" and data.c_contiguous:
        return data
    return bytearray(1 if x else 0 for x in data)


def latlon_to_zone_number(latitude: float, longitude: float) -> int:
    """Return the UTM zone number (1..60) for a WGS84 (latitude, longitude) coordinate."""
    z = _native.latlon_to_zone_export(float(latitude), float(longitude))
    if z == 0:
        raise ValueError(f"coordinate out of UTM bounds: lat={latitude}, lon={longitude}")
    return z


def latlon_to_zone_letter(latitude: float) -> str:
    """Return the UTM latitude band letter ('C'..'X', omitting 'I' and 'O')."""
    idx = _native.lat_to_band_index_export(float(latitude))
    if idx < 0:
        raise ValueError(f"latitude out of UTM bounds [-80, 84]: {latitude}")
    return ZONE_LETTERS[idx]


def _resolve_northern(zone_letter: str | None, northern: bool | None) -> bool:
    if zone_letter is None and northern is None:
        raise ValueError("either zone_letter or northern must be specified")
    if zone_letter is not None and northern is not None:
        raise ValueError("cannot specify both zone_letter and northern")
    if zone_letter is not None:
        if not isinstance(zone_letter, str) or len(zone_letter) != 1:
            raise ValueError(f"invalid zone_letter: {zone_letter!r}")
        up = zone_letter.upper()
        if up not in ZONE_LETTERS:
            raise ValueError(f"invalid zone_letter: {zone_letter!r}")
        return up >= "N"
    return bool(northern)


def from_latlon(
    latitude: float,
    longitude: float,
    force_zone_number: int | None = None,
    force_zone_letter: str | None = None,
) -> tuple[float, float, int, str]:
    """Convert WGS84 (latitude, longitude) in degrees to (easting, northing, zone_number, zone_letter)."""
    if type(latitude) is float:
        lat_f = latitude
    elif isinstance(latitude, int) and not isinstance(latitude, bool):
        lat_f = float(latitude)
    else:
        raise TypeError("latitude must be a real number")
    if type(longitude) is float:
        lon_f = longitude
    elif isinstance(longitude, int) and not isinstance(longitude, bool):
        lon_f = float(longitude)
    else:
        raise TypeError("longitude must be a real number")

    fz = 0 if force_zone_number is None else int(force_zone_number)
    if force_zone_number is not None and (fz < 1 or fz > 60):
        raise ValueError(f"force_zone_number must be in 1..60, got {force_zone_number}")

    out_en = _scratch_pair()
    signed_zone = _native.from_latlon_single_export(lat_f, lon_f, fz, out_en)
    if signed_zone == 0:
        raise ValueError(f"coordinate out of UTM bounds: lat={latitude}, lon={longitude}")
    zone = signed_zone if signed_zone > 0 else -signed_zone
    easting = out_en[0]
    northing = out_en[1]

    if force_zone_letter is None:
        letter = "X" if lat_f >= 72.0 else ZONE_LETTERS[int((lat_f + 80.0) // 8.0)]
    else:
        letter = force_zone_letter.upper()
        if len(letter) != 1 or letter not in ZONE_LETTERS:
            raise ValueError(f"invalid force_zone_letter: {force_zone_letter!r}")
        want_north = letter >= "N"
        is_north = signed_zone > 0
        if want_north and not is_north:
            northing -= 10000000.0
        elif not want_north and is_north:
            northing += 10000000.0
    return (easting, northing, zone, letter)


def to_latlon(
    easting: float,
    northing: float,
    zone_number: int,
    zone_letter: str | None = None,
    northern: bool | None = None,
    strict: bool = True,
) -> tuple[float, float]:
    """Convert UTM (easting, northing, zone_number, zone_letter/northern) to WGS84 (latitude, longitude)."""
    if not isinstance(easting, (int, float)) or isinstance(easting, bool):
        raise TypeError("easting must be a real number")
    if not isinstance(northing, (int, float)) or isinstance(northing, bool):
        raise TypeError("northing must be a real number")
    if not isinstance(zone_number, int) or isinstance(zone_number, bool):
        raise TypeError("zone_number must be an int")
    is_north = _resolve_northern(zone_letter, northern)
    out_ll = _scratch_pair()
    ok = _native.to_latlon_single_export(
        float(easting),
        float(northing),
        zone_number,
        is_north,
        bool(strict),
        out_ll,
    )
    if ok == 0:
        raise ValueError(
            f"invalid UTM coordinate: easting={easting}, northing={northing}, zone={zone_number}"
        )
    return (out_ll[0], out_ll[1])


def from_latlon_batch(
    latitudes: Sequence[float] | array.array | memoryview,
    longitudes: Sequence[float] | array.array | memoryview,
    *,
    force_zone_number: int = 0,
    out_easting: array.array | memoryview | None = None,
    out_northing: array.array | memoryview | None = None,
    out_zones: array.array | memoryview | None = None,
    out_northern: bytearray | array.array | memoryview | None = None,
) -> tuple[array.array | memoryview, array.array | memoryview, array.array | memoryview, bytearray | array.array | memoryview]:
    """Zero-copy batch WGS84 (latitudes, longitudes) -> (easting, northing, zones, northern)."""
    lats_buf = _as_f64_buffer(latitudes)
    lons_buf = _as_f64_buffer(longitudes)
    n = len(lats_buf)
    if len(lons_buf) != n:
        raise ValueError("latitudes and longitudes must have the same length")
    oe = out_easting if out_easting is not None else array.array("d", [0.0]) * n
    on = out_northing if out_northing is not None else array.array("d", [0.0]) * n
    oz = out_zones if out_zones is not None else array.array("q", [0]) * n
    oh = out_northern if out_northern is not None else bytearray(n)
    if n == 0:
        return (oe, on, oz, oh)
    rc = _native.from_latlon_batch_export(lats_buf, lons_buf, oe, on, oz, oh, int(force_zone_number))
    if rc < 0:
        raise ValueError("invalid coordinates, force_zone_number, or output buffer lengths")
    return (oe, on, oz, oh)


def to_latlon_batch(
    eastings: Sequence[float] | array.array | memoryview,
    northings: Sequence[float] | array.array | memoryview,
    zones: Sequence[int] | array.array | memoryview,
    northern: Sequence[bool | int] | bytes | bytearray | memoryview | array.array,
    *,
    strict: bool = True,
    out_latitudes: array.array | memoryview | None = None,
    out_longitudes: array.array | memoryview | None = None,
) -> tuple[array.array | memoryview, array.array | memoryview]:
    """Zero-copy batch UTM -> WGS84 (latitudes, longitudes)."""
    e_buf = _as_f64_buffer(eastings)
    n_buf = _as_f64_buffer(northings)
    z_buf = _as_i64_buffer(zones)
    h_buf = _as_u8_buffer(northern)
    n = len(e_buf)
    if len(n_buf) != n or len(z_buf) != n or len(h_buf) != n:
        raise ValueError("eastings, northings, zones, and northern must have the same length")
    olats = out_latitudes if out_latitudes is not None else array.array("d", [0.0]) * n
    olons = out_longitudes if out_longitudes is not None else array.array("d", [0.0]) * n
    if n == 0:
        return (olats, olons)
    rc = _native.to_latlon_batch_export(e_buf, n_buf, z_buf, h_buf, bool(strict), olats, olons)
    if rc < 0:
        raise ValueError("invalid UTM coordinates or output buffer lengths")
    return (olats, olons)
