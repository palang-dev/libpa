# `utm-pa` Custom Batch Loop Template

When projecting millions of GPS coordinates and applying spatial predicates in Python, per-point interpreter overhead dominates. This template moves your entire projection + filter loop into native LLVM code over zero-copy arrays.

## 1. Edit the Loop Body

Open [`custom_batch.pa`](./custom_batch.pa) and edit only the section between:

```python
# === BEGIN USER LOOP BODY ===
...
# === END USER LOOP BODY ===
```

You already have:
- `lats: span[float]` & `lons: span[float]` — zero-copy WGS84 coordinate buffers
- `ref_easting`, `ref_northing`, `ref_zone`, `max_dist_m` — validated reference UTM target and radius
- `out_indices: span[int]` & `out_dists: span[float]` — pre-allocated writable output buffers from Python

## 2. Compile to a Direct-Import `.so` Module (One Command)

```bash
pac build --shared --mode prod -I ../pa custom_batch.pa -o custom_batch.so
```

## 3. Import Directly in Python (Zero `ctypes`)

```python
import array
import custom_batch
import utm_pa

ref_e, ref_n, ref_z, _ = utm_pa.from_latlon(35.6812, 139.7671)
lats = array.array("d", [35.6812, 35.6895, 34.6937])
lons = array.array("d", [139.7671, 139.6917, 135.5023])
out_idx = array.array("q", [0] * len(lats))
out_dist = array.array("d", [0.0] * len(lats))

hits = custom_batch.filter_geofence_batch(
    lats, lons, ref_e, ref_n, ref_z, 10000.0, out_idx, out_dist
)
print([(out_idx[i], round(out_dist[i], 1)) for i in range(hits)])
```
