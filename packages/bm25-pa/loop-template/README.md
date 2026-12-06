# `bm25-pa` Custom Batch Loop Template

When combining Okapi BM25 lexical scoring with domain-specific metadata boosts, recency decay, or score thresholds over large corpora, Python loops dominate latency. This template keeps your flat CSR corpus zero-copy and moves scoring + boosting + top-K heap ranking into native LLVM code.

## 1. Edit the Loop Body

Open [`custom_batch.pa`](./custom_batch.pa) and edit only the section between:

```python
# === BEGIN USER LOOP BODY ===
...
# === END USER LOOP BODY ===
```

You already have:
- `doc_tokens: span[uint]` & `doc_offsets: span[int]` — flat CSR token corpus (`index.csr_buffers`)
- `boosts: span[float]` — per-document multiplier array
- `q_terms: span[uint]` & `q_idfs: span[float]` — encoded query arrays (`index.encode_query(q)`)
- `out_indices: span[int]` & `out_scores: span[float]` — pre-allocated top-K output buffers

## 2. Compile to a Direct-Import `.so` Module (One Command)

```bash
pac build --shared --mode prod -I ../pa custom_batch.pa -o custom_batch.so
```

## 3. Import Directly in Python (Zero `ctypes`)

```python
import array
import custom_batch
from bm25_pa import BM25Index

idx = BM25Index(["llvm native compiler", "python runtime loop", "llvm zero copy compiler"])
tokens, offsets = idx.csr_buffers
q_terms, q_idfs = idx.encode_query("llvm compiler")
boosts = array.array("d", [1.0, 1.0, 1.5])
out_i = array.array("q", [0, 0])
out_s = array.array("d", [0.0, 0.0])

cnt = custom_batch.boosted_topk_batch(
    tokens, offsets, boosts, q_terms, q_idfs, idx.avgdl, idx.k1, idx.b, 0.01, 2, out_i, out_s
)
print([(out_i[i], round(out_s[i], 4)) for i in range(cnt)])
```
