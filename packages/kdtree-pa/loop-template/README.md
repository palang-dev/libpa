# `kdtree-pa` Custom Batch Loop Template

When matching tens of thousands of query points against a spatial KD-Tree and applying custom distance thresholds or scoring logic in Python, interpreter loop overhead dominates. This template keeps all flat-array tree buffers zero-copy and moves the entire match loop into native LLVM code.

## 1. Edit the Loop Body

Open [`custom_batch.pa`](./custom_batch.pa) and edit only the section between:

```python
# === BEGIN USER LOOP BODY ===
...
# === END USER LOOP BODY ===
```

You already have:
- `tx: span[float]`, `ty: span[float]`, `tidx: span[int]` — zero-copy pre-built 2D KD-Tree buffers (`tree.tree_buffers`)
- `qx: span[float]`, `qy: span[float]`, `max_dist: float` — query batch and threshold
- `out_qidx: span[int]`, `out_nidx: span[int]`, `out_dist: span[float]` — pre-allocated writable outputs

## 2. Compile to a Direct-Import `.so` Module (One Command)

```bash
pac build --shared --mode prod -I ../pa custom_batch.pa -o custom_batch.so
```

## 3. Import Directly in Python (Zero `ctypes`)

```python
import array
import custom_batch
from kdtree_pa import KDTree2D

tree = KDTree2D([0.0, 10.0, 20.0], [0.0, 10.0, 20.0])
tx, ty, tidx = tree.tree_buffers

qx = array.array("d", [0.1, 5.0, 19.9])
qy = array.array("d", [0.1, 5.0, 20.2])
out_q = array.array("q", [0] * 3)
out_n = array.array("q", [0] * 3)
out_d = array.array("d", [0.0] * 3)

hits = custom_batch.match_within_radius_2d(tx, ty, tidx, qx, qy, 1.0, out_q, out_n, out_d)
print([(out_q[i], out_n[i], round(out_d[i], 3)) for i in range(hits)])
```
