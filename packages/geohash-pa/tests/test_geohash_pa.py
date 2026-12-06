"""Known-vector, differential, antimeridian, adversarial, and loop-template tests for geohash-pa."""

from __future__ import annotations

import importlib.util
import math
import random
import shutil
import subprocess
import sys
from array import array
from pathlib import Path

import pytest

import geohash_pa as gh

PKG_ROOT = Path(__file__).resolve().parent.parent

_B32 = "0123456789bcdefghjkmnpqrstuvwxyz"


def _py_ref_encode(lat: float, lon: float, precision: int) -> str:
    lat_lo, lat_hi = -90.0, 90.0
    lon_lo, lon_hi = -180.0, 180.0
    is_lon = True
    bit = 0
    ch = 0
    out: list[str] = []
    while len(out) < precision:
        if is_lon:
            mid = 0.5 * (lon_lo + lon_hi)
            if lon >= mid:
                ch = (ch << 1) | 1
                lon_lo = mid
            else:
                ch = ch << 1
                lon_hi = mid
        else:
            mid = 0.5 * (lat_lo + lat_hi)
            if lat >= mid:
                ch = (ch << 1) | 1
                lat_lo = mid
            else:
                ch = ch << 1
                lat_hi = mid
        is_lon = not is_lon
        bit += 1
        if bit == 5:
            out.append(_B32[ch])
            bit = 0
            ch = 0
    return "".join(out)


def test_package_metadata_and_pa_lib_dir() -> None:
    pa_dir = gh.pa_lib_dir()
    assert pa_dir.is_dir()
    assert (pa_dir / "geohash.pa").is_file()


@pytest.mark.parametrize(
    "lat,lon,precision,expected",
    [
        (42.6, -5.6, 5, "ezs42"),
        (35.681236, 139.767125, 7, "xn76urx"),
        (37.7749295, -122.4194155, 7, "9q8yyk8"),
        (51.507351, -0.127758, 7, "gcpvj0d"),
    ],
)
def test_known_geohash_vectors(lat: float, lon: float, precision: int, expected: str) -> None:
    code = gh.encode(lat, lon, precision=precision)
    assert code == expected
    box = gh.decode(code)
    assert abs(box.lat - lat) <= box.lat_err + 1e-12
    assert abs(box.lon - lon) <= box.lon_err + 1e-12


def test_differential_random_global_and_neighbors() -> None:
    rng = random.Random(2026)
    for precision in (1, 4, 7, 9, 12):
        for _ in range(30):
            lat = rng.uniform(-85.0, 85.0)
            lon = rng.uniform(-179.9, 179.9)
            code = gh.encode(lat, lon, precision=precision)
            assert code == _py_ref_encode(lat, lon, precision)
            box = gh.decode(code)
            assert abs(box.lat - lat) <= box.lat_err + 1e-12
            assert abs(box.lon - lon) <= box.lon_err + 1e-12

    # Neighbor symmetry: moving N then S returns original cell; E then W returns original cell
    base = "xn76urx"
    nbrs = gh.neighbors(base)
    assert len(nbrs) == 8 and len(set(nbrs.values())) == 8
    assert gh.neighbor(nbrs["n"], -1, 0) == base
    assert gh.neighbor(nbrs["e"], 0, -1) == base
    assert gh.neighbor(nbrs["sw"], 1, 1) == base

    # Antimeridian wraparound
    east_edge = gh.encode(0.0, 179.99, precision=5)
    wrapped = gh.neighbor(east_edge, 0, 1)
    assert gh.decode(wrapped).lon < -170.0


def test_batch_encode_and_decode_parity() -> None:
    rng = random.Random(7)
    lats = array("d", [rng.uniform(-80.0, 80.0) for _ in range(200)])
    lons = array("d", [rng.uniform(-179.0, 179.0) for _ in range(200)])
    codes = gh.encode_batch(lats, lons, precision=8)
    assert codes == [gh.encode(a, b, precision=8) for a, b in zip(lats, lons)]

    raw = gh.encode_batch_bytes(lats, lons, precision=8)
    dec_lats, dec_lons = gh.decode_batch(raw, precision=8)
    for i, c in enumerate(codes):
        box = gh.decode(c)
        assert math.isclose(dec_lats[i], box.lat, abs_tol=1e-12)
        assert math.isclose(dec_lons[i], box.lon, abs_tol=1e-12)


def test_adversarial_inputs_and_buffer_safety() -> None:
    for bad in [(91.0, 0.0), (-91.0, 0.0), (0.0, 181.0), (float("nan"), 0.0), (0.0, float("inf"))]:
        with pytest.raises(ValueError):
            gh.encode(bad[0], bad[1], precision=6)
    with pytest.raises(ValueError):
        gh.encode(0.0, 0.0, precision=0)
    with pytest.raises(ValueError):
        gh.encode(0.0, 0.0, precision=13)
    for bad_code in ("", "a", "i", "l", "o", "ezs42!", "0" * 13):
        with pytest.raises(ValueError):
            gh.decode(bad_code)
    with pytest.raises(ValueError):
        gh.encode_batch_bytes(array("d", [1.0, 2.0]), array("d", [1.0]), precision=6)


def test_loop_template_end_to_end(tmp_path: Path) -> None:
    pac = shutil.which("pac")
    if pac is None:
        cand = Path(sys.executable).parent / "pac"
        if cand.is_file():
            pac = str(cand)
    if pac is None:
        pytest.skip("pac not found")
    template = PKG_ROOT / "loop-template" / "custom_batch.pa"
    ext = ".pyd" if sys.platform == "win32" else ".so"
    so_path = tmp_path / f"custom_batch{ext}"
    subprocess.run(
        [pac, "build", "--shared", "--mode", "prod", "-I", str(gh.pa_lib_dir()), str(template), "-o", str(so_path)],
        check=True,
    )
    spec = importlib.util.spec_from_file_location("custom_batch", so_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    lats = array("d", [35.6812, 37.7749, 35.6762, 51.5074])
    lons = array("d", [139.7671, -122.4194, 139.7503, -0.1278])
    out_idx = array("q", [0]) * 4
    hits = mod.filter_by_geohash_prefix(lats, lons, b"xn76", out_idx)
    assert hits == 2
    assert list(out_idx[:hits]) == [0, 2]
