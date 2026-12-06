"""Differential, statistical, adversarial, and loop-template E2E tests for bloom-pa."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from array import array
from pathlib import Path

import pytest

import bloom_pa as bp

PKG_ROOT = Path(__file__).resolve().parent.parent


def test_package_metadata_and_pa_lib_dir() -> None:
    pa_dir = bp.pa_lib_dir()
    assert pa_dir.is_dir()
    assert (pa_dir / "bloom.pa").is_file()


def test_bloom_zero_false_negatives_and_fpr_bound() -> None:
    n = 2_000
    bf = bp.BloomFilter.from_capacity(capacity=n, false_positive_rate=0.01)
    inserted = [f"user:{i}".encode() for i in range(n)]
    bf.add_batch(inserted)

    # Strict Bloom invariant: ZERO false negatives
    assert all(bf.contains_batch(inserted))
    for k in inserted[:50]:
        assert k in bf

    # Empirical false-positive rate should be well under 3% (target 1%)
    unseen = [f"other:{i}".encode() for i in range(2_000)]
    fps = sum(bf.contains_batch(unseen))
    assert fps / len(unseen) < 0.03

    st = bf.stats()
    assert st.total_bits == bf.n_bits
    assert 0 < st.set_bits < st.total_bits
    assert 0.0 < st.fill_ratio < 1.0


def test_hyperloglog_cardinality_accuracy() -> None:
    hll = bp.HyperLogLog(precision=12)
    keys = [f"event-{i % 5000}".encode() for i in range(15_000)]
    assert hll.add_batch(keys) == len(keys)
    est = hll.count()
    # Standard error for p=12 (m=4096) is ~1.04/sqrt(4096) ~= 1.6%; allow generous 8% bound
    assert abs(est - 5000.0) / 5000.0 < 0.08


def test_count_min_sketch_never_underestimates() -> None:
    cms = bp.CountMinSketch(width=512, depth=5)
    truth: dict[bytes, int] = {}
    batch: list[bytes] = []
    for i in range(200):
        k = f"tok-{i % 40}".encode()
        batch.append(k)
        truth[k] = truth.get(k, 0) + 1
    cms.add_batch(batch)
    cms.add(b"heavy-hitter", count=500)
    truth[b"heavy-hitter"] = 500

    # Strict CMS invariant: estimate >= true count
    for k, true_cnt in truth.items():
        est = cms.estimate(k)
        assert est >= true_cnt
        assert est <= true_cnt + 20


def test_adversarial_inputs_and_buffer_safety() -> None:
    with pytest.raises(ValueError):
        bp.BloomFilter(0, 3)
    with pytest.raises(ValueError):
        bp.BloomFilter.from_capacity(100, 1.5)
    with pytest.raises(ValueError):
        bp.HyperLogLog(precision=2)
    with pytest.raises(ValueError):
        bp.CountMinSketch(width=0, depth=4)

    bf = bp.BloomFilter(64, 3)
    with pytest.raises(ValueError):
        bf.add_batch_buffers(b"abc", array("q", [0, 10]))
    with pytest.raises(ValueError):
        bf.contains_batch_buffers(b"abc", array("q", [0, 3]), out_flags=bytearray(2))

    cms = bp.CountMinSketch(32, 3)
    with pytest.raises(ValueError):
        cms.add(b"x", count=-1)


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
        [pac, "build", "--shared", "--mode", "prod", "-I", str(bp.pa_lib_dir()), str(template), "-o", str(so_path)],
        check=True,
    )
    spec = importlib.util.spec_from_file_location("custom_batch", so_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    bf = bp.BloomFilter(4096, 5)
    stream = [b"a", b"b", b"a", b"c", b"b", b"d"]
    offsets = array("q", [0])
    buf = bytearray()
    for item in stream:
        buf.extend(item)
        offsets.append(len(buf))
    out_novel = array("q", [0]) * len(stream)
    n_novel = mod.dedup_stream_keys(bf.buffer, bf.n_bits, bf.n_hashes, buf, offsets, out_novel)
    assert n_novel == 4
    assert list(out_novel[:n_novel]) == [0, 1, 3, 5]
