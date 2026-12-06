# `dijkstra-pa` Custom Batch Loop Template (Tier 3)

Use this template when you need custom per-query routing logic (SLA budget filtering, A*/Dijkstra hybrid dispatch, dynamic OD-matrix aggregation, or early-exit dispatch) compiled into a zero-copy native Python extension.

## 3-Step Workflow

1. Edit the `# === BEGIN USER LOOP BODY ===` section in `custom_batch.pa`.
2. Build directly into a Python extension (no `ctypes` required):
   ```bash
   pac build --shared --mode prod -I ../pa custom_batch.pa -o custom_batch.so
   ```
3. Import and call from Python with `array.array` or NumPy buffers:
   ```python
   import custom_batch
   within_sla = custom_batch.batch_route_with_budget(
       indptr, indices, weights, num_nodes,
       xs, ys, 0, 1.0,
       srcs, dsts, 250.0, 1, out_dists,
   )
   ```
