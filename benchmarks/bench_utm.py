#!/usr/bin/env python3
"""Isolated 4-way benchmark for utm-pa."""
from __future__ import annotations

import tempfile
from pathlib import Path

from _common import (
    compile_bench_targets,
    ensure_native_built,
    find_pac,
    print_4way_table,
    run_pure_pa_binary,
    run_py_worker,
)

N_POINTS = 100_000
MAX_DIST_M = 10_000.0
TRIALS = 3

WORKER_CODE = r'''
import array, json, math, time

mode, py_root, loop_dir, n_pts, max_dist_m = (
    sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), float(sys.argv[5])
)

lats = array.array("d", [0.0] * n_pts)
lons = array.array("d", [0.0] * n_pts)
for i in range(n_pts):
    if i % 10 == 0:
        lats[i] = 35.6812 + ((i % 100) - 50) * 0.001
        lons[i] = 139.7671 + (((i // 10) % 100) - 50) * 0.001
    else:
        lats[i] = 35.6812 + 0.35 + (i % 50) * 0.002
        lons[i] = 139.7671 + 0.35 + (i % 50) * 0.002

_K0, _R, _F = 0.9996, 6378137.0, 1.0 / 298.257223563
_E = 2.0 * _F - _F * _F
_E2, _E3, _EP2 = _E * _E, _E ** 3, _E / (1.0 - _E)
_M1 = 1.0 - _E / 4.0 - 3.0 * _E2 / 64.0 - 5.0 * _E3 / 256.0
_M2 = 3.0 * _E / 8.0 + 3.0 * _E2 / 32.0 + 45.0 * _E3 / 1024.0
_M3 = 15.0 * _E2 / 256.0 + 45.0 * _E3 / 1024.0
_M4 = 35.0 * _E3 / 3072.0
_DEG2RAD, _C_LON_RAD = math.pi / 180.0, math.radians((54 - 1) * 6 - 180 + 3)


def py_from_latlon_z54(lat: float, lon: float) -> tuple[float, float]:
    lat_r, lon_r = lat * _DEG2RAD, lon * _DEG2RAD
    s, c = math.sin(lat_r), math.cos(lat_r)
    t = s / c
    t2 = t * t
    t4 = t2 * t2
    n = _R / math.sqrt(1.0 - _E * s * s)
    cc = _EP2 * c * c
    dlon = (lon_r - _C_LON_RAD + math.pi) % (2.0 * math.pi) - math.pi
    a = c * dlon
    a2 = a * a
    a3, a4, a5, a6 = a2 * a, a2 * a2, a2 * a2 * a, a2 * a2 * a2
    m = _R * (_M1 * lat_r - _M2 * math.sin(2.0 * lat_r) + _M3 * math.sin(4.0 * lat_r) - _M4 * math.sin(6.0 * lat_r))
    easting = _K0 * n * (a + a3 / 6.0 * (1.0 - t2 + cc) + a5 / 120.0 * (5.0 - 18.0 * t2 + t4 + 72.0 * cc - 58.0 * _EP2)) + 500000.0
    northing = _K0 * (m + n * t * (a2 / 2.0 + a4 / 24.0 * (5.0 - t2 + 9.0 * cc + 4.0 * cc * cc) + a6 / 720.0 * (61.0 - 58.0 * t2 + t4 + 600.0 * cc - 330.0 * _EP2)))
    return easting, northing


ref_e, ref_n = py_from_latlon_z54(35.6812, 139.7671)
max_d2 = max_dist_m * max_dist_m

if mode == "python":
    t0 = time.perf_counter()
    hits = []
    for i in range(n_pts):
        e, n = py_from_latlon_z54(lats[i], lons[i])
        d2 = (e - ref_e) ** 2 + (n - ref_n) ** 2
        if d2 <= max_d2:
            hits.append((i, round(math.sqrt(d2), 3)))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
elif mode == "single":
    sys.path.insert(0, py_root)
    from utm_pa import from_latlon
    t0 = time.perf_counter()
    hits = []
    for i in range(n_pts):
        e, n, _, _ = from_latlon(lats[i], lons[i], force_zone_number=54)
        d2 = (e - ref_e) ** 2 + (n - ref_n) ** 2
        if d2 <= max_d2:
            hits.append((i, round(math.sqrt(d2), 3)))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
elif mode == "loop_template":
    sys.path.insert(0, loop_dir)
    import custom_batch
    out_idx = array.array("q", [0] * n_pts)
    out_dist = array.array("d", [0.0] * n_pts)
    t0 = time.perf_counter()
    n_hits = custom_batch.filter_geofence_batch(lats, lons, ref_e, ref_n, 54, max_dist_m, out_idx, out_dist)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    hits = [(out_idx[i], round(out_dist[i], 3)) for i in range(n_hits)]
else:
    raise SystemExit(f"unknown mode: {mode}")

print(json.dumps({"ms": elapsed_ms, "rss_mb": peak_rss_mb(), "hits": len(hits), "sample": hits[:5]}))
'''

PURE_PA_BENCH = f'''from utm import from_latlon_point


def main() -> int:
    n = {N_POINTS}
    ref = from_latlon_point(lat=35.6812, lon=139.7671, force_zone=54)
    max_d2 = {MAX_DIST_M} * {MAX_DIST_M}
    hits = 0
    for i in range(n):
        lat = 35.6812 + 0.35 + float(i % 50) * 0.002
        lon = 139.7671 + 0.35 + float(i % 50) * 0.002
        if i % 10 == 0:
            lat = 35.6812 + float((i % 100) - 50) * 0.001
            lon = 139.7671 + float(((i // 10) % 100) - 50) * 0.001
        pt = from_latlon_point(lat=lat, lon=lon, force_zone=54)
        de = pt.easting - ref.easting
        dn = pt.northing - ref.northing
        if de * de + dn * dn <= max_d2:
            hits += 1
    print(hits)
    return 0
'''


def main() -> None:
    pac = find_pac()
    pkg_dir, py_root = ensure_native_built("utm-pa")
    with tempfile.TemporaryDirectory() as tmp:
        _, pure_bin = compile_bench_targets(pac, pkg_dir, PURE_PA_BENCH, Path(tmp))
        py_ms, py_rss, py_rec = run_py_worker(WORKER_CODE, ["python", str(py_root), tmp, str(N_POINTS), str(MAX_DIST_M)], TRIALS)
        sg_ms, sg_rss, sg_rec = run_py_worker(WORKER_CODE, ["single", str(py_root), tmp, str(N_POINTS), str(MAX_DIST_M)], TRIALS)
        lt_ms, lt_rss, lt_rec = run_py_worker(WORKER_CODE, ["loop_template", str(py_root), tmp, str(N_POINTS), str(MAX_DIST_M)], TRIALS)
        pa_ms, pa_rss, pa_out = run_pure_pa_binary(pure_bin, TRIALS)

    assert py_rec["hits"] == sg_rec["hits"] == lt_rec["hits"] == int(pa_out)
    assert py_rec["sample"] == sg_rec["sample"] == lt_rec["sample"]
    print_4way_table(
        f"Project {N_POINTS:,} WGS84 GPS points to UTM Zone 54N + 10 km geofence ({py_rec['hits']:,} matches)",
        TRIALS,
        [
            ("Pure Python (`for` loop)", "CPython", py_ms, py_rss),
            ("`utm-pa` single-call (`utm_pa.from_latlon`)", "CPython + `.so`", sg_ms, sg_rss),
            ("`loop-template` batch (`custom_batch.filter_geofence_batch`)", "CPython + `.so`", lt_ms, lt_rss),
            ("Pure Pa Standalone (`pac build --mode prod`)", "Native (No Python)", pa_ms, pa_rss),
        ],
    )


if __name__ == "__main__":
    main()
