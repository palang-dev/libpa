#!/usr/bin/env python3
"""Isolated 4-way benchmark for geohash-pa."""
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

N_POINTS = 50_000
PRECISION = 9
TRIALS = 3

WORKER_CODE = r'''
import array, json, time

mode, py_root, loop_dir, n_pts, prec = (
    sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
)

lats = array.array("d", [-60.0 + float((i * 7919) % 120000) * 0.001 for i in range(n_pts)])
lons = array.array("d", [-170.0 + float((i * 104729) % 340000) * 0.001 for i in range(n_pts)])
B32 = b"0123456789bcdefghjkmnpqrstuvwxyz"

def py_encode_into(lat, lon, p, out, base):
    lat_lo, lat_hi = -90.0, 90.0
    lon_lo, lon_hi = -180.0, 180.0
    is_lon = True
    bit = 0
    ch = 0
    w = 0
    while w < p:
        if is_lon:
            mid = 0.5 * (lon_lo + lon_hi)
            if lon >= mid:
                ch = (ch << 1) | 1
                lon_lo = mid
            else:
                ch <<= 1
                lon_hi = mid
        else:
            mid = 0.5 * (lat_lo + lat_hi)
            if lat >= mid:
                ch = (ch << 1) | 1
                lat_lo = mid
            else:
                ch <<= 1
                lat_hi = mid
        is_lon = not is_lon
        bit += 1
        if bit == 5:
            out[base + w] = B32[ch]
            w += 1
            bit = 0
            ch = 0

if mode == "python":
    out = bytearray(n_pts * prec)
    t0 = time.perf_counter()
    for i in range(n_pts):
        py_encode_into(lats[i], lons[i], prec, out, i * prec)
    chk = sum(out)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    result = chk
elif mode == "single":
    sys.path.insert(0, py_root)
    import geohash_pa as gh
    t0 = time.perf_counter()
    chk = 0
    for i in range(n_pts):
        for b in gh.encode(lats[i], lons[i], precision=prec).encode("ascii"):
            chk += b
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    result = chk
elif mode == "batch":
    sys.path.insert(0, py_root)
    import geohash_pa as gh
    out = bytearray(n_pts * prec)
    t0 = time.perf_counter()
    gh.encode_batch_bytes(lats, lons, precision=prec, out_bytes=out)
    chk = sum(out)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    result = chk

print(json.dumps({"ms": elapsed_ms, "rss_mb": peak_rss_mb(), "result": result}))
'''

PURE_PA_CODE = f'''
from geohash import geohash_encode_batch


def main() -> int:
    n_pts = {N_POINTS}
    prec = {PRECISION}
    lats_buf = [0.0] * n_pts
    lons_buf = [0.0] * n_pts
    for i in range(n_pts):
        lats_buf[i] = -60.0 + float((i * 7919) % 120000) * 0.001
        lons_buf[i] = -170.0 + float((i * 104729) % 340000) * 0.001
    out_buf = [u8(0)] * (n_pts * prec)
    lats = span(lats_buf, 0, n_pts)
    lons = span(lons_buf, 0, n_pts)
    out = span(out_buf, 0, n_pts * prec)

    geohash_encode_batch(lats=lats, lons=lons, precision=prec, out_bytes=mut(out))
    chk = 0
    for i in range(n_pts * prec):
        chk += int(out[i])
    print(chk)
    return 0
'''


def main() -> int:
    pac = find_pac()
    pkg, py_root = ensure_native_built("geohash-pa")

    with tempfile.TemporaryDirectory() as tmp:
        loop_so, pure_bin = compile_bench_targets(pac, pkg, PURE_PA_CODE, Path(tmp))
        extra = [str(py_root), str(loop_so.parent), str(N_POINTS), str(PRECISION)]
        py_ms, py_rss, py_rec = run_py_worker(WORKER_CODE, ["python", *extra], TRIALS)
        s_ms, s_rss, s_rec = run_py_worker(WORKER_CODE, ["single", *extra], TRIALS)
        b_ms, b_rss, b_rec = run_py_worker(WORKER_CODE, ["batch", *extra], TRIALS)
        pa_ms, pa_rss, pa_out = run_pure_pa_binary(pure_bin, TRIALS)

    pa_chk = int(pa_out.splitlines()[0])
    assert py_rec["result"] == s_rec["result"] == b_rec["result"] == pa_chk, (
        f"Parity mismatch: py={py_rec['result']} single={s_rec['result']} batch={b_rec['result']} pa={pa_chk}"
    )

    print_4way_table(
        f"WGS84 Base32 Geohash encode ({N_POINTS:,} coords -> precision-{PRECISION})",
        TRIALS,
        [
            ("Pure Python (Base32 geohash)", "CPython", py_ms, py_rss),
            ("Python + `geohash-pa` (per-coord loop)", "CPython + Pa", s_ms, s_rss),
            ("Python + `geohash-pa` (`encode_batch_bytes`)", "CPython + Pa", b_ms, b_rss),
            ("Pure Pa binary (`from geohash import ...`)", "Native (no Python)", pa_ms, pa_rss),
        ],
    )
    print(f"\nParity verified: byte_checksum={pa_chk} (exact match across all 4 modes).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
