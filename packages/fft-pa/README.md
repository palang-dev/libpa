# fft-pa

Fast, zero-dependency iterative Radix-2 Cooley–Tukey FFT / IFFT, Hann windowing, magnitude spectrum, peak frequency detection, and zero-copy batch STFT — compiled from pure [Pa](https://github.com/palang-dev/pa) via LLVM into a tiny `cp311-abi3` native wheel (plus `cp310`).

## Install

```bash
pip install fft-pa
```

## Quick Start (Python)

```python
import math
import fft_pa as fp

n = 64
sig = [math.cos(2.0 * math.pi * 7 * k / n) for k in range(n)]
re, im = fp.fft(sig)
pk = fp.peak_frequency_bin(re, im)  # PeakBin(bin_index=7, magnitude=32.0)
mag = fp.magnitude_spectrum(re, im, one_sided=True)
rec_re, rec_im = fp.ifft(re, im)
```

## Pure Pa Import

`fft-pa` exposes its pure Pa Radix-2 FFT engine via the `pa_lang.libs` entry point (`from fft import fft_inplace, hann_window, magnitude_spectrum, peak_frequency_bin, fft_batch_magnitude`) with zero Python runtime dependency.

## Benchmark (Isolated 4-Way, Linux x86_64)

Workload: Radix-2 Hann FFT magnitude (`400` frames × `256` points), 3-run median, 100% exact parity (`total_mag=66578.9289`).

| Implementation | Runtime | Median Time | Speedup | Peak RSS |
|---|---|---:|---:|---:|
| Pure Python (iterative Radix-2 FFT) | CPython | 181.78 ms | 1.0x | 17.6 MB |
| Python + `fft-pa` (per-frame loop) | CPython + Pa | 22.57 ms | 8.1x | 17.8 MB |
| Python + `fft-pa` (`fft_batch_magnitude`) | CPython + Pa | 2.43 ms | 74.7x | 18.2 MB |
| Pure Pa binary (`from fft import ...`) | Native (no Python) | 9.49 ms | 19.2x | 3.6 MB |

Reproduce: `python benchmarks/bench_fft.py`
