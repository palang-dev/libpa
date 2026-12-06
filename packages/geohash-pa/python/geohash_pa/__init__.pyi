from array import array
from pathlib import Path
from typing import NamedTuple, Sequence

__version__: str

class GeohashBox(NamedTuple):
    lat: float
    lon: float
    lat_err: float
    lon_err: float

def encode(lat: float, lon: float, precision: int = 9) -> str: ...
def decode(code: str | bytes | bytearray | memoryview) -> GeohashBox: ...
def neighbor(code: str | bytes | bytearray | memoryview, dlat: int, dlon: int) -> str: ...
def neighbors(code: str | bytes | bytearray | memoryview) -> dict[str, str]: ...
def encode_batch_bytes(
    lats: Sequence[float] | array,
    lons: Sequence[float] | array,
    precision: int = 9,
    out_bytes: bytearray | None = None,
) -> bytearray: ...
def encode_batch(
    lats: Sequence[float] | array,
    lons: Sequence[float] | array,
    precision: int = 9,
) -> list[str]: ...
def decode_batch(
    codes: bytes | bytearray | memoryview | Sequence[str],
    precision: int | None = None,
    out_lats: array | None = None,
    out_lons: array | None = None,
) -> tuple[array, array]: ...
def pa_lib_dir() -> Path: ...
