#!/usr/bin/env python3
"""Isolated 4-way benchmark for fft-pa."""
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

N_FRAMES = 400
FRAME_SIZE = 256
TRIALS = 3

WORKER_CODE = r'''
import array, json, math, time

mode, py_root, loop_dir, n_frames, fsize = (
    sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
)

signals = array.array("d", [0.0] * (n_frames * fsize))
two_pi = 2.0 * math.pi
for f in range(n_frames):
    freq = float(5 + (f % 40))
    base = f * fsize
    for i in range(fsize):
        signals[base + i] = math.cos(two_pi * freq * i / fsize) + 0.3 * math.sin(two_pi * 3.0 * i / fsize)

def py_fft_inplace(re, im):
    n = len(re)
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j >= bit:
            j -= bit
            bit >>= 1
        j += bit
        if i < j:
            re[i], re[j] = re[j], re[i]
            im[i], im[j] = im[j], im[i]
    size = 2
    while size <= n:
        half = size >> 1
        step = -two_pi / size
        wlen_r, wlen_i = math.cos(step), math.sin(step)
        for start in range(0, n, size):
            wr, wi = 1.0, 0.0
            for k in range(half):
                u = start + k
                v = u + half
                tr = wr * re[v] - wi * im[v]
                ti = wr * im[v] + wi * re[v]
                re[v] = re[u] - tr
                im[v] = im[u] - ti
                re[u] += tr
                im[u] += ti
                wr, wi = wr * wlen_r - wi * wlen_i, wr * wlen_i + wi * wlen_r
        size <<= 1

bins = fsize // 2 + 1
if mode == "python":
    hann = [0.5 * (1.0 - math.cos(two_pi * i / (fsize - 1))) for i in range(fsize)]
    t0 = time.perf_counter()
    acc = 0.0
    for f in range(n_frames):
        base = f * fsize
        re = [signals[base + i] * hann[i] for i in range(fsize)]
        im = [0.0] * fsize
        py_fft_inplace(re, im)
        for k in range(bins):
            acc += math.hypot(re[k], im[k])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    result = round(acc, 4)
elif mode == "single":
    sys.path.insert(0, py_root)
    import fft_pa as fp
    mv = memoryview(signals)
    re_buf = array.array("d", [0.0]) * fsize
    im_buf = array.array("d", [0.0]) * fsize
    mag_buf = array.array("d", [0.0]) * bins
    t0 = time.perf_counter()
    acc = 0.0
    for f in range(n_frames):
        base = f * fsize
        fp.hann_window(mv[base : base + fsize], out=re_buf)
        for i in range(fsize):
            im_buf[i] = 0.0
        fp.fft_inplace(re_buf, im_buf, inverse=False)
        fp.magnitude_spectrum(re_buf, im_buf, one_sided=True, out=mag_buf)
        acc += sum(mag_buf)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    result = round(acc, 4)
elif mode == "batch":
    sys.path.insert(0, py_root)
    import fft_pa as fp
    out_mags = array.array("d", [0.0]) * (n_frames * bins)
    t0 = time.perf_counter()
    fp.fft_batch_magnitude(signals, n_frames=n_frames, frame_size=fsize, apply_hann=True, out_mags=out_mags)
    acc = sum(out_mags)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    result = round(acc, 4)

print(json.dumps({"ms": elapsed_ms, "rss_mb": peak_rss_mb(), "result": result}))
'''

PURE_PA_CODE = f'''
from fft import fft_batch_magnitude


def main() -> int:
    n_frames = {N_FRAMES}
    fsize = {FRAME_SIZE}
    bins = (fsize >> 1) + 1
    two_pi = 6.283185307179586476925286766559
    sig_buf = [0.0] * (n_frames * fsize)
    for f in range(n_frames):
        freq = float(5 + (f % 40))
        base = f * fsize
        for i in range(fsize):
            sig_buf[base + i] = cos(two_pi * freq * float(i) / float(fsize)) + 0.3 * sin(two_pi * 3.0 * float(i) / float(fsize))
    out_buf = [0.0] * (n_frames * bins)
    sigs = span(sig_buf, 0, n_frames * fsize)
    out = span(out_buf, 0, n_frames * bins)

    fft_batch_magnitude(signals=sigs, n_frames=n_frames, frame_size=fsize, apply_hann=True, out_mags=mut(out))
    acc = 0.0
    for i in range(n_frames * bins):
        acc = acc + out[i]
    print(acc)
    return 0
'''


def main() -> int:
    pac = find_pac()
    pkg, py_root = ensure_native_built("fft-pa")

    with tempfile.TemporaryDirectory() as tmp:
        loop_so, pure_bin = compile_bench_targets(pac, pkg, PURE_PA_CODE, Path(tmp))
        extra = [str(py_root), str(loop_so.parent), str(N_FRAMES), str(FRAME_SIZE)]
        py_ms, py_rss, py_rec = run_py_worker(WORKER_CODE, ["python", *extra], TRIALS)
        s_ms, s_rss, s_rec = run_py_worker(WORKER_CODE, ["single", *extra], TRIALS)
        b_ms, b_rss, b_rec = run_py_worker(WORKER_CODE, ["batch", *extra], TRIALS)
        pa_ms, pa_rss, pa_out = run_pure_pa_binary(pure_bin, TRIALS)

    pa_acc = round(float(pa_out.splitlines()[0]), 4)
    assert py_rec["result"] == s_rec["result"] == b_rec["result"] == pa_acc, (
        f"Parity mismatch: py={py_rec['result']} single={s_rec['result']} batch={b_rec['result']} pa={pa_acc}"
    )

    print_4way_table(
        f"Radix-2 Hann FFT magnitude ({N_FRAMES} frames x {FRAME_SIZE} pts)",
        TRIALS,
        [
            ("Pure Python (iterative Radix-2 FFT)", "CPython", py_ms, py_rss),
            ("Python + `fft-pa` (per-frame loop)", "CPython + Pa", s_ms, s_rss),
            ("Python + `fft-pa` (`fft_batch_magnitude`)", "CPython + Pa", b_ms, b_rss),
            ("Pure Pa binary (`from fft import ...`)", "Native (no Python)", pa_ms, pa_rss),
        ],
    )
    print(f"\nParity verified: total_mag={pa_acc} (exact match across all 4 modes).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
