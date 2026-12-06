"""Differential, round-trip, adversarial, and loop-template E2E tests for utm-pa."""
from __future__ import annotations

import array
import importlib
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import utm_pa
from utm_pa import (
    _native,
    from_latlon,
    from_latlon_batch,
    latlon_to_zone_letter,
    latlon_to_zone_number,
    to_latlon,
    to_latlon_batch,
)

PKG_DIR = Path(__file__).resolve().parent.parent
SHARED_EXT = ".pyd" if sys.platform == "win32" else ".so"

# Independent pure-Python WGS84 Snyder reference
_K0 = 0.9996
_R = 6378137.0
_F = 1.0 / 298.257223563
_E = 2.0 * _F - _F * _F
_E2 = _E * _E
_E3 = _E2 * _E
_EP2 = _E / (1.0 - _E)
_M1 = 1.0 - _E / 4.0 - 3.0 * _E2 / 64.0 - 5.0 * _E3 / 256.0
_M2 = 3.0 * _E / 8.0 + 3.0 * _E2 / 32.0 + 45.0 * _E3 / 1024.0
_M3 = 15.0 * _E2 / 256.0 + 45.0 * _E3 / 1024.0
_M4 = 35.0 * _E3 / 3072.0


def ref_from_latlon(lat: float, lon: float) -> tuple[float, float, int, str]:
    if 56.0 <= lat < 64.0 and 3.0 <= lon < 12.0:
        zone = 32
    elif 72.0 <= lat <= 84.0 and 0.0 <= lon < 42.0:
        if lon < 9.0:
            zone = 31
        elif lon < 21.0:
            zone = 33
        elif lon < 33.0:
            zone = 35
        else:
            zone = 37
    else:
        zone = max(1, min(60, int(math.floor((lon + 180.0) / 6.0)) + 1))

    letter = "X" if lat >= 72.0 else utm_pa.ZONE_LETTERS[int(math.floor((lat + 80.0) / 8.0))]
    lat_r = math.radians(lat)
    lon_r = math.radians(lon)
    c_lon = math.radians((zone - 1) * 6 - 180 + 3)
    s, c = math.sin(lat_r), math.cos(lat_r)
    t = s / c
    t2 = t * t
    n = _R / math.sqrt(1.0 - _E * s * s)
    cc = _EP2 * c * c
    dlon = (lon_r - c_lon + math.pi) % (2.0 * math.pi) - math.pi
    a = c * dlon
    m = _R * (_M1 * lat_r - _M2 * math.sin(2 * lat_r) + _M3 * math.sin(4 * lat_r) - _M4 * math.sin(6 * lat_r))
    easting = _K0 * n * (
        a
        + a**3 / 6.0 * (1.0 - t2 + cc)
        + a**5 / 120.0 * (5.0 - 18.0 * t2 + t2**2 + 72.0 * cc - 58.0 * _EP2)
    ) + 500000.0
    northing = _K0 * (
        m
        + n * t * (
            a**2 / 2.0
            + a**4 / 24.0 * (5.0 - t2 + 9.0 * cc + 4.0 * cc**2)
            + a**6 / 720.0 * (61.0 - 58.0 * t2 + t2**2 + 600.0 * cc - 330.0 * _EP2)
        )
    )
    if lat < 0.0:
        northing += 10000000.0
    return easting, northing, zone, letter


def test_package_name_and_pa_libs_entry():
    assert utm_pa.__name__ == "utm_pa"
    pa_dir = Path(utm_pa._pa_libs_dir())
    assert (pa_dir / "utm.pa").is_file()


@pytest.mark.parametrize(
    "lat,lon",
    [
        (0.0, 0.0),
        (35.6812, 139.7671),       # Tokyo (54S)
        (37.7749, -122.4194),      # San Francisco (10S)
        (51.5074, -0.1278),        # London (30U)
        (-33.8688, 151.2093),      # Sydney (56H)
        (-22.9068, -43.1729),      # Rio de Janeiro (23K)
        (60.3913, 5.3221),         # Bergen, Norway (32V exception)
        (78.2232, 15.6267),        # Longyearbyen, Svalbard (33X exception)
        (74.5, 4.0),               # Svalbard 31X
        (79.0, 25.0),              # Svalbard 35X
        (80.0, 38.0),              # Svalbard 37X
        (-80.0, -180.0),           # Boundary min
        (84.0, 180.0),             # Boundary max
    ],
)
def test_differential_and_roundtrip(lat: float, lon: float):
    ref_e, ref_n, ref_z, ref_l = ref_from_latlon(lat, lon)
    e, n, z, l = from_latlon(lat, lon)
    assert z == ref_z
    assert l == ref_l
    assert math.isclose(e, ref_e, rel_tol=0.0, abs_tol=1e-6)
    assert math.isclose(n, ref_n, rel_tol=0.0, abs_tol=1e-6)

    lat2, lon2 = to_latlon(e, n, z, zone_letter=l)
    assert math.isclose(lat2, lat, rel_tol=0.0, abs_tol=1e-7)
    # 180.0 wraps to -180.0 identically on the antimeridian
    lon_diff = ((lon2 - lon + 180.0) % 360.0) - 180.0
    assert abs(lon_diff) < 1e-7


def test_zone_helpers_and_force_zone():
    assert latlon_to_zone_number(60.39, 5.32) == 32
    assert latlon_to_zone_letter(60.39) == "V"
    assert latlon_to_zone_letter(-33.8688) == "H"
    e, n, z, l = from_latlon(35.6812, 139.7671, force_zone_number=53)
    assert z == 53 and l == "S"
    lat2, lon2 = to_latlon(e, n, 53, northern=True)
    assert math.isclose(lat2, 35.6812, abs_tol=1e-6)
    assert math.isclose(lon2, 139.7671, abs_tol=1e-6)


def test_batch_zero_copy_roundtrip():
    lats = array.array("d", [35.6812, -33.8688, 60.3913, 37.7749, 0.0])
    lons = array.array("d", [139.7671, 151.2093, 5.3221, -122.4194, 0.0])
    oe = array.array("d", [0.0] * len(lats))
    on = array.array("d", [0.0] * len(lats))
    oz = array.array("q", [0] * len(lats))
    oh = bytearray(len(lats))

    re, rn, rz, rh = from_latlon_batch(
        lats, lons, out_easting=oe, out_northing=on, out_zones=oz, out_northern=oh
    )
    assert re is oe and rn is on and rz is oz and rh is oh

    rlats, rlons = to_latlon_batch(oe, on, oz, oh)
    for i in range(len(lats)):
        assert math.isclose(rlats[i], lats[i], abs_tol=1e-7)
        assert math.isclose(rlons[i], lons[i], abs_tol=1e-7)

    # Empty batch
    e0, n0, z0, h0 = from_latlon_batch([], [])
    assert len(e0) == len(n0) == len(z0) == len(h0) == 0


def test_adversarial_inputs_and_buffer_safety():
    # Out-of-bounds, NaN, Inf
    for bad in (float("nan"), float("inf"), float("-inf"), 85.0, -81.0):
        with pytest.raises(ValueError):
            from_latlon(bad, 0.0)
    with pytest.raises(ValueError):
        from_latlon(0.0, 181.0)
    with pytest.raises(ValueError):
        to_latlon(500000.0, 0.0, 0, northern=True)
    with pytest.raises(ValueError):
        to_latlon(500000.0, 0.0, 31)  # neither zone_letter nor northern
    with pytest.raises(ValueError):
        to_latlon(float("nan"), 0.0, 31, northern=True)
    with pytest.raises(TypeError):
        from_latlon("35.0", 139.0)  # type: ignore[arg-type]

    # Read-only buffer passed to writable span must fail cleanly (BufferError / TypeError)
    ro_f64 = memoryview(bytes(16)).cast("d")
    with pytest.raises((BufferError, TypeError)):
        _native.from_latlon_single_export(35.0, 139.0, 0, ro_f64)

    # Mismatched dtype (int64 instead of float64)
    bad_dtype = array.array("q", [0, 0])
    with pytest.raises((TypeError, ValueError)):
        _native.from_latlon_single_export(35.0, 139.0, 0, bad_dtype)

    # Overlapping / aliased input & writable output buffer must be rejected
    buf = array.array("d", [35.0, 36.0])
    lons = array.array("d", [139.0, 140.0])
    on = array.array("d", [0.0, 0.0])
    oz = array.array("q", [0, 0])
    oh = bytearray(2)
    with pytest.raises((BufferError, ValueError)):
        _native.from_latlon_batch_export(buf, lons, buf, on, oz, oh, 0)

    # NaN inside batch must return -1 -> ValueError
    with pytest.raises(ValueError):
        from_latlon_batch([35.0, float("nan")], [139.0, 140.0])


def test_loop_template_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pac = (
        os.environ.get("PA_PAC")
        or shutil.which("pac")
        or str(PKG_DIR.parent.parent.parent / "pa" / ".venv" / "bin" / "pac")
    )
    so_path = tmp_path / f"custom_batch{SHARED_EXT}"
    subprocess.run(
        [
            pac, "build", "--shared", "--mode", "prod",
            "-I", str(PKG_DIR / "pa"),
            str(PKG_DIR / "loop-template" / "custom_batch.pa"),
            "-o", str(so_path),
        ],
        check=True,
    )
    assert so_path.is_file()

    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    mod = importlib.import_module("custom_batch")

    ref_e, ref_n, ref_z, _ = from_latlon(35.6812, 139.7671)
    # Tokyo Station (0m), Shinjuku (~6.9km), Osaka (~400km)
    lats = array.array("d", [35.6812, 35.6895, 34.6937])
    lons = array.array("d", [139.7671, 139.6917, 135.5023])
    out_idx = array.array("q", [0] * 3)
    out_dist = array.array("d", [0.0] * 3)

    hits = mod.filter_geofence_batch(lats, lons, ref_e, ref_n, ref_z, 10000.0, out_idx, out_dist)
    assert hits == 2
    assert list(out_idx[:hits]) == [0, 1]
    assert out_dist[0] < 1e-6
    assert 6000.0 < out_dist[1] < 8000.0

    # Invalid radius / zone must return -1 cleanly
    assert mod.filter_geofence_batch(lats, lons, ref_e, ref_n, 0, 10000.0, out_idx, out_dist) == -1
    assert mod.filter_geofence_batch(lats, lons, ref_e, ref_n, ref_z, -1.0, out_idx, out_dist) == -1
