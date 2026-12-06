"""fft-pa: Zero-dependency iterative Radix-2 FFT / IFFT and spectral analysis compiled from Pa."""

from __future__ import annotations

from array import array
from pathlib import Path
from typing import NamedTuple, Sequence

from . import _native

__all__ = [
    "PeakBin",
    "__version__",
    "fft",
    "fft_batch_magnitude",
    "fft_inplace",
    "hann_window",
    "ifft",
    "magnitude_spectrum",
    "pa_lib_dir",
    "peak_frequency_bin",
]

__version__ = "0.1.0"


class PeakBin(NamedTuple):
    bin_index: int
    magnitude: float


def _as_f64(values: Sequence[float] | array) -> array:
    if isinstance(values, array) and values.typecode == "d":
        return values
    return array("d", values)


def fft_inplace(re: array, im: array, inverse: bool = False) -> None:
    """In-place Radix-2 FFT (or IFFT when inverse=True) on float64 array('d') buffers."""
    n = int(_native.fft_inplace_export(re, im, bool(inverse)))
    if n < 0:
        raise ValueError("re and im must have identical power-of-two lengths and finite values")


def fft(re: Sequence[float] | array, im: Sequence[float] | array | None = None) -> tuple[array, array]:
    """Compute forward Radix-2 FFT, returning (real_array, imag_array)."""
    r = array("d", re)
    m = array("d", im) if im is not None else array("d", [0.0]) * len(r)
    fft_inplace(r, m, inverse=False)
    return r, m


def ifft(re: Sequence[float] | array, im: Sequence[float] | array) -> tuple[array, array]:
    """Compute inverse Radix-2 FFT, returning (real_array, imag_array)."""
    r = array("d", re)
    m = array("d", im)
    fft_inplace(r, m, inverse=True)
    return r, m


def hann_window(signal: Sequence[float] | array, out: array | None = None) -> array:
    """Apply Hann window to a real signal."""
    src = _as_f64(signal)
    dst = out if out is not None else array("d", [0.0]) * len(src)
    n = int(_native.hann_window_export(src, dst))
    if n < 0:
        raise ValueError("signal must be non-empty, finite, and match out length")
    return dst


def magnitude_spectrum(
    re: Sequence[float] | array,
    im: Sequence[float] | array,
    one_sided: bool = True,
    out: array | None = None,
) -> array:
    """Compute magnitude spectrum sqrt(re^2 + im^2)."""
    r = _as_f64(re)
    m = _as_f64(im)
    out_len = (len(r) // 2) + 1 if one_sided else len(r)
    dst = out if out is not None else array("d", [0.0]) * out_len
    n = int(_native.magnitude_spectrum_export(r, m, dst))
    if n < 0:
        raise ValueError("invalid re/im lengths, non-finite values, or mismatched out buffer")
    return dst


def peak_frequency_bin(re: Sequence[float] | array, im: Sequence[float] | array) -> PeakBin:
    """Return the dominant one-sided frequency bin (bin_index, magnitude)."""
    r = _as_f64(re)
    m = _as_f64(im)
    bin_idx, mag, valid = _native.peak_frequency_bin_export(r, m)
    if not valid:
        raise ValueError("re and im must be non-empty, equal length, and finite")
    return PeakBin(int(bin_idx), float(mag))


def fft_batch_magnitude(
    signals: Sequence[float] | array,
    n_frames: int,
    frame_size: int,
    apply_hann: bool = False,
    out_mags: array | None = None,
) -> array:
    """Zero-copy batch real-signal one-sided FFT magnitude over n_frames * frame_size floats."""
    src = _as_f64(signals)
    bins = (frame_size // 2) + 1
    dst = out_mags if out_mags is not None else array("d", [0.0]) * (n_frames * bins)
    n = int(_native.fft_batch_magnitude_export(src, int(n_frames), int(frame_size), bool(apply_hann), dst))
    if n < 0:
        raise ValueError("invalid frame_size (must be power of two), buffer shapes, or non-finite values")
    return dst


def pa_lib_dir() -> Path:
    """Return the directory containing fft-pa's pure Pa source files (`pa/`)."""
    here = Path(__file__).resolve().parent
    bundled = here / "_pa"
    if bundled.is_dir():
        return bundled
    return here.parent.parent / "pa"


def _pa_libs_dir() -> str:
    """Entry point for `pa_lang.libs` static imports (`from fft import ...`)."""
    return str(pa_lib_dir())
