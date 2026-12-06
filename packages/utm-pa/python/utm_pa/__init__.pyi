import array
from collections.abc import Sequence

ZONE_LETTERS: str

FloatBuf = Sequence[float] | array.array | memoryview
IntBuf = Sequence[int] | array.array | memoryview
BoolBuf = Sequence[bool | int] | bytes | bytearray | array.array | memoryview

def latlon_to_zone_number(latitude: float, longitude: float) -> int: ...
def latlon_to_zone_letter(latitude: float) -> str: ...
def from_latlon(
    latitude: float,
    longitude: float,
    force_zone_number: int | None = None,
    force_zone_letter: str | None = None,
) -> tuple[float, float, int, str]: ...
def to_latlon(
    easting: float,
    northing: float,
    zone_number: int,
    zone_letter: str | None = None,
    northern: bool | None = None,
    strict: bool = True,
) -> tuple[float, float]: ...
def from_latlon_batch(
    latitudes: FloatBuf,
    longitudes: FloatBuf,
    *,
    force_zone_number: int = 0,
    out_easting: array.array | memoryview | None = None,
    out_northing: array.array | memoryview | None = None,
    out_zones: array.array | memoryview | None = None,
    out_northern: bytearray | array.array | memoryview | None = None,
) -> tuple[array.array | memoryview, array.array | memoryview, array.array | memoryview, bytearray | array.array | memoryview]: ...
def to_latlon_batch(
    eastings: FloatBuf,
    northings: FloatBuf,
    zones: IntBuf,
    northern: BoolBuf,
    *,
    strict: bool = True,
    out_latitudes: array.array | memoryview | None = None,
    out_longitudes: array.array | memoryview | None = None,
) -> tuple[array.array | memoryview, array.array | memoryview]: ...
