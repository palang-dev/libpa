#!/usr/bin/env python3
"""Isolated 4-way benchmark for bloom-pa."""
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

N_KEYS = 40_000
N_BITS = 524_288
N_HASHES = 7
TRIALS = 3

WORKER_CODE = r'''
import array, json, time

mode, py_root, loop_dir, n_keys, n_bits, n_hashes = (
    sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
)

buf = bytearray()
offsets = array.array("q", [0])
for i in range(n_keys):
    k = f"session:{i % 25000:06d}".encode("ascii")
    buf.extend(k)
    offsets.append(len(buf))

MASK62 = 4611686018427387903

def py_hash_slice(data, s, e):
    h1 = 2166136261
    h2 = 3735928559
    for i in range(s, e):
        b = data[i]
        h1 = ((h1 ^ b) * 1099511628211) & MASK62
        h2 = ((h2 ^ (b + 17)) * 6364136223846793005 + 1442695040888963407) & MASK62
    h1 = ((h1 ^ (h1 >> 30)) * 2654435761) & MASK62
    h1 = h1 ^ (h1 >> 27)
    h2 = ((h2 ^ (h2 >> 29)) * 2246822519) & MASK62
    h2 = (h2 ^ (h2 >> 28)) | 1
    return h1, h2

if mode == "python":
    bits = bytearray((n_bits + 7) // 8)
    t0 = time.perf_counter()
    novel = 0
    for i in range(n_keys):
        h1, h2 = py_hash_slice(buf, offsets[i], offsets[i + 1])
        present = True
        cur = h1
        for _ in range(n_hashes):
            bidx = cur % n_bits
            if (bits[bidx >> 3] & (1 << (bidx & 7))) == 0:
                present = False
                break
            cur = (cur + h2) & MASK62
        if not present:
            cur = h1
            for _ in range(n_hashes):
                bidx = cur % n_bits
                bits[bidx >> 3] |= (1 << (bidx & 7))
                cur = (cur + h2) & MASK62
            novel += 1
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    result = novel
elif mode == "single":
    sys.path.insert(0, py_root)
    import bloom_pa as bp
    bf = bp.BloomFilter(n_bits, n_hashes)
    mv = memoryview(buf)
    t0 = time.perf_counter()
    novel = 0
    for i in range(n_keys):
        k = mv[offsets[i] : offsets[i + 1]]
        if k not in bf:
            bf.add(k)
            novel += 1
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    result = novel
elif mode == "batch":
    sys.path.insert(0, py_root)
    sys.path.insert(0, loop_dir)
    import bloom_pa as bp
    import custom_batch
    bf = bp.BloomFilter(n_bits, n_hashes)
    out_novel = array.array("q", [0]) * n_keys
    t0 = time.perf_counter()
    novel = custom_batch.dedup_stream_keys(bf.buffer, bf.n_bits, bf.n_hashes, buf, offsets, out_novel)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    result = int(novel)

print(json.dumps({"ms": elapsed_ms, "rss_mb": peak_rss_mb(), "result": result}))
'''

PURE_PA_CODE = f'''
from bloom import bloom_add, bloom_contains


def _write_key(buf, base, val) -> None:
    # "session:DDDDDD" (14 bytes)
    buf[base + 0] = u8(115)
    buf[base + 1] = u8(101)
    buf[base + 2] = u8(115)
    buf[base + 3] = u8(115)
    buf[base + 4] = u8(105)
    buf[base + 5] = u8(111)
    buf[base + 6] = u8(110)
    buf[base + 7] = u8(58)
    v = val
    for j in range(6):
        d = v % 10
        buf[base + 13 - j] = u8(48 + d)
        v = v // 10


def main() -> int:
    n_keys = {N_KEYS}
    n_bits = {N_BITS}
    n_hashes = {N_HASHES}
    klen = 14
    keys_buf = [u8(0)] * (n_keys * klen)
    for i in range(n_keys):
        _write_key(buf=mut(keys_buf), base=i * klen, val=i % 25000)
    keys = span(keys_buf, 0, n_keys * klen)
    bits_buf = [u8(0)] * ((n_bits + 7) >> 3)
    bits = span(bits_buf, 0, (n_bits + 7) >> 3)

    novel = 0
    for i in range(n_keys):
        k = span(keys, i * klen, klen)
        if bloom_contains(bits=bits, n_bits=n_bits, n_hashes=n_hashes, key=k) == 0:
            bloom_add(bits=mut(bits), n_bits=n_bits, n_hashes=n_hashes, key=k)
            novel += 1
    print(novel)
    return 0
'''


def main() -> int:
    pac = find_pac()
    pkg, py_root = ensure_native_built("bloom-pa")

    with tempfile.TemporaryDirectory() as tmp:
        loop_so, pure_bin = compile_bench_targets(pac, pkg, PURE_PA_CODE, Path(tmp))
        extra = [str(py_root), str(loop_so.parent), str(N_KEYS), str(N_BITS), str(N_HASHES)]
        py_ms, py_rss, py_rec = run_py_worker(WORKER_CODE, ["python", *extra], TRIALS)
        s_ms, s_rss, s_rec = run_py_worker(WORKER_CODE, ["single", *extra], TRIALS)
        b_ms, b_rss, b_rec = run_py_worker(WORKER_CODE, ["batch", *extra], TRIALS)
        pa_ms, pa_rss, pa_out = run_pure_pa_binary(pure_bin, TRIALS)

    pa_novel = int(pa_out.splitlines()[0])
    assert py_rec["result"] == s_rec["result"] == b_rec["result"] == pa_novel, (
        f"Parity mismatch: py={py_rec['result']} single={s_rec['result']} batch={b_rec['result']} pa={pa_novel}"
    )

    print_4way_table(
        f"Bloom filter streaming dedup ({N_KEYS:,} keys, {N_BITS:,} bits, k={N_HASHES})",
        TRIALS,
        [
            ("Pure Python (double-hash Bloom)", "CPython", py_ms, py_rss),
            ("Python + `bloom-pa` (per-key loop)", "CPython + Pa", s_ms, s_rss),
            ("Python + `bloom-pa` (`loop-template` batch)", "CPython + Pa", b_ms, b_rss),
            ("Pure Pa binary (`from bloom import ...`)", "Native (no Python)", pa_ms, pa_rss),
        ],
    )
    print(f"\nParity verified: novel_keys={pa_novel} (exact match across all 4 modes).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
