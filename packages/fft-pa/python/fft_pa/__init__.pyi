from array import array
from pathlib import Path
from typing import NamedTuple, Sequence

__version__: str

class PeakBin(NamedTuple):
    bin_index: int
    magnitude: float

def fft_inplace(re: array, im: array, inverse: bool = False) -> None: ...
def fft(re: Sequence[float] | array, im: Sequence[float] | array | None = None) -> tuple[array, array]: ...
def ifft(re: Sequence[float] | array, im: Sequence[float] | array) -> tuple[array, array]: ...
def hann_window(signal: Sequence[float] | array, out: array | None = None) -> array: ...
def magnitude_spectrum(
    re: Sequence[float] | array,
    im: Sequence[float] | array,
    one_sided: bool = True,
    out: array | None = None,
) -> array: ...
def peak_frequency_bin(re: Sequence[float] | array, im: Sequence[float] | array) -> PeakBin: ...
def fft_batch_magnitude(
    signals: Sequence[float] | array,
    n_frames: int,
    frame_size: int,
    apply_hann: bool = False,
    out_mags: array | None = None,
) -> array: ...
def pa_lib_dir() -> Path: ...
