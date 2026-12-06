"""Differential, Parseval/round-trip, adversarial, and loop-template E2E tests for fft-pa."""

from __future__ import annotations

import cmath
import importlib.util
import math
import random
import shutil
import subprocess
import sys
from array import array
from pathlib import Path

import pytest

import fft_pa as fp

PKG_ROOT = Path(__file__).resolve().parent.parent


def _dft_ref(re: list[float], im: list[float]) -> tuple[list[float], list[float]]:
    n = len(re)
    out_r: list[float] = []
    out_i: list[float] = []
    for k in range(n):
        acc = 0j
        for j in range(n):
            acc += complex(re[j], im[j]) * cmath.exp(-2j * math.pi * k * j / n)
        out_r.append(acc.real)
        out_i.append(acc.imag)
    return out_r, out_i


def test_package_metadata_and_pa_lib_dir() -> None:
    pa_dir = fp.pa_lib_dir()
    assert pa_dir.is_dir()
    assert (pa_dir / "fft.pa").is_file()


@pytest.mark.parametrize("n", [1, 2, 4, 8, 32, 128])
def test_fft_matches_exact_dft_and_roundtrips(n: int) -> None:
    rng = random.Random(100 + n)
    re = [rng.uniform(-5.0, 5.0) for _ in range(n)]
    im = [rng.uniform(-5.0, 5.0) for _ in range(n)]
    ref_r, ref_i = _dft_ref(re, im)
    got_r, got_i = fp.fft(re, im)
    for a, b in zip(got_r, ref_r):
        assert math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-10)
    for a, b in zip(got_i, ref_i):
        assert math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-10)

    # Parseval energy conservation: sum |x|^2 == (1/n) sum |X|^2
    time_energy = sum(r * r + m * m for r, m in zip(re, im))
    freq_energy = sum(r * r + m * m for r, m in zip(got_r, got_i)) / n
    assert math.isclose(time_energy, freq_energy, rel_tol=1e-10, abs_tol=1e-10)

    # Round-trip IFFT(FFT(x)) == x
    inv_r, inv_i = fp.ifft(got_r, got_i)
    for a, b in zip(inv_r, re):
        assert math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-10)
    for a, b in zip(inv_i, im):
        assert math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-10)


def test_hann_magnitude_peak_and_batch_parity() -> None:
    n = 64
    sig = [math.cos(2.0 * math.pi * 7 * k / n) for k in range(n)]
    r, m = fp.fft(sig)
    pk = fp.peak_frequency_bin(r, m)
    assert pk.bin_index == 7
    assert math.isclose(pk.magnitude, n / 2.0, rel_tol=1e-10)

    mag_one = fp.magnitude_spectrum(r, m, one_sided=True)
    assert len(mag_one) == n // 2 + 1
    assert math.isclose(mag_one[7], n / 2.0, rel_tol=1e-10)

    win = fp.hann_window(sig)
    assert math.isclose(win[0], 0.0, abs_tol=1e-12)
    assert math.isclose(win[-1], 0.0, abs_tol=1e-12)

    # Batch parity with and without Hann window
    sig2 = [math.cos(2.0 * math.pi * 13 * k / n) for k in range(n)]
    flat = array("d", sig + sig2)
    for apply_hann in (False, True):
        batch = fp.fft_batch_magnitude(flat, n_frames=2, frame_size=n, apply_hann=apply_hann)
        bins = n // 2 + 1
        for idx, frame in enumerate((sig, sig2)):
            f_in = fp.hann_window(frame) if apply_hann else frame
            fr, fm = fp.fft(f_in)
            ref_mag = fp.magnitude_spectrum(fr, fm, one_sided=True)
            for b in range(bins):
                assert math.isclose(batch[idx * bins + b], ref_mag[b], rel_tol=1e-10, abs_tol=1e-10)


def test_adversarial_inputs_and_buffer_safety() -> None:
    # Non-power-of-two length
    with pytest.raises(ValueError):
        fp.fft([1.0, 2.0, 3.0])
    # Empty
    with pytest.raises(ValueError):
        fp.fft([])
    # NaN / Inf
    with pytest.raises(ValueError):
        fp.fft([1.0, float("nan"), 0.0, 0.0])
    with pytest.raises(ValueError):
        fp.fft([1.0, float("inf"), 0.0, 0.0])
    # Mismatched buffers
    with pytest.raises(ValueError):
        fp.fft_inplace(array("d", [1.0, 2.0]), array("d", [0.0]))
    with pytest.raises(ValueError):
        fp.fft_batch_magnitude(array("d", [0.0] * 16), n_frames=2, frame_size=8, out_mags=array("d", [0.0] * 3))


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
        [pac, "build", "--shared", "--mode", "prod", "-I", str(fp.pa_lib_dir()), str(template), "-o", str(so_path)],
        check=True,
    )
    spec = importlib.util.spec_from_file_location("custom_batch", so_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    n = 32
    f0 = [math.cos(2.0 * math.pi * 2 * k / n) for k in range(n)]  # bin 2 (outside 4..10)
    f1 = [math.cos(2.0 * math.pi * 6 * k / n) for k in range(n)]  # bin 6 (hit!)
    f2 = [0.01 * math.cos(2.0 * math.pi * 8 * k / n) for k in range(n)]  # too quiet
    f3 = [math.cos(2.0 * math.pi * 9 * k / n) for k in range(n)]  # bin 9 (hit!)
    signals = array("d", f0 + f1 + f2 + f3)
    out_idx = array("q", [0]) * 4
    out_bin = array("q", [0]) * 4
    out_mag = array("d", [0.0]) * 4
    hits = mod.detect_tonal_frames(signals, 4, n, 4, 10, 5.0, out_idx, out_bin, out_mag)
    assert hits == 2
    assert list(out_idx[:hits]) == [1, 3]
    assert list(out_bin[:hits]) == [6, 9]
