# `pa-rag` — Zero-Libc Pure-Pa Resident RAG Daemon (`pa-ragd`) & Intelligent CLI Search (`pa-search`)

Pure-Pa, zero-libc, zero-dependency static ELF64 tooling compiled with `pac build --backend fast` (Linux x86-64):

- **`pa-ragd`** (~42 KB static ELF64): Multi-workgroup resident HTTP RAG micro-engine using `fs_mmap_ro` zero-copy corpus mapping, UTF-8 character bi-gram inverted indexing (CJK + English + code symbols without MeCab/tokenizers), ASCII case-folding, per-workgroup isolation, live synonym expansion, integer BM25 + exact-token boost, and zero-leak `fs_munmap_ro` hot reloads.
- **`pa-search`** (~58 KB static ELF64): Global terminal search CLI that connects to resident `pa-ragd` over loopback TCP (`net_connect_v4`) for millisecond semantic/BM25 retrieval across **source code, logs, docs, and chat history** — and automatically falls back to local zero-copy `fs_mmap_ro` directory scanning when offline. Includes a dedicated **`--agent`** token-budgeted output mode for Claude Code / Gemini CLI / Codex.

---

## Benchmarks (Full Process Cold Startup Included)

Measured on a real multi-language repository (`/home/soso/pa`, 4,372 indexed chunks / 58,045 UTF-8 bi-grams across 5 workgroups; Linux x86-64, 7-run median):

### Cold Process Startup (`--help` / `--version`)

| Binary | Median | Min | Relative |
| :--- | ---: | ---: | :--- |
| **`pa-search` (58 KB static zero-libc)** | **0.50 ms** | **0.47 ms** | **1.0×** |
| GNU `grep --version` | 1.41 ms | 1.38 ms | 2.8× slower |
| `git --version` | 1.56 ms | 1.50 ms | 3.1× slower |
| `rg --version` (Rust ripgrep) | 1.84 ms | 1.80 ms | 3.7× slower |

### End-to-End Retrieval (Startup + Search + Format)

| Workload | `pa-search --agent` (via `pa-ragd`) | `rg` (ripgrep) | `grep -rn` (junk dirs excluded) |
| :--- | ---: | ---: | ---: |
| Code symbol (`rag_search_json`, `--scope code`) | **6.13 ms** (1.86 KB) | 10.56 ms (266 B) | 437.17 ms (266 B) |
| Docs lookup (`PA_E072`, `--scope docs`) | **1.96 ms** (1.87 KB) | 5.31 ms (2.40 KB) | 1.90 ms (2.40 KB, unranked) |
| Multi-term concept (`PA_E072 零拷贝`, `--scope all`) | **3.71 ms** (**1.86 KB**) | 11.80 ms (46.3 KB) | 638.24 ms (20.5 KB) |
| Code offline fallback (`--local --scope docs`) | **23.07 ms** (1.87 KB) | — | — |

---

## Build & Install

```bash
cd packages/pa-rag
./build.sh --install    # Compiles pa-ragd (~42 KB) + pa-search (~58 KB) and symlinks into ~/.local/bin
```

Run standalone end-to-end tests:

```bash
python3 -m unittest packages/pa-rag/tests/test_pa_rag.py -v
```

---

## CLI Usage (`pa-search`)

```bash
# 1. Default terminal-highlighted search (connects to pa-ragd, falls back to fs_mmap_ro)
pa-search "PA_E072 零拷贝" --top 5

# 2. Scope to source code & logs, docs, or chat memory
pa-search "rag_search_json" --scope code --top 5
pa-search "borrow checker" --scope docs
pa-search "deployment plan" --scope chat

# 3. AI Coding Agent low-token mode (deduplicated, strict byte budget, exact Lstart-Lend)
pa-search "net_listen" --scope code --agent --top 5 --max-chars 1600

# 4. Machine-readable JSON & raw pipeline output
pa-search "PA_E072" --json
pa-search "PA_E072" --raw | less
```

See [PA_SEARCH_SKILL.md](./PA_SEARCH_SKILL.md) for a copy-paste skill snippet instructing Claude Code / Gemini CLI / Codex to prefer `pa-search --agent` before broad `grep` scans.

---

## `pa-ragd` Protocol Reference

Start the resident daemon:

```bash
pa-ragd --host 127.0.0.1 --port 18765 --corpus corpus_all.bin --syns synonyms_all.tsv
```

- **Corpus format (`corpus_all.bin`)**: Records separated by `\x1eCHUNK\n` followed by 6 header lines (`wg_id`, `chunk_id`, `kind` in `session|doc|upload|code`, `source`, `title`, `updated_at`) and multi-line UTF-8 body.
- **Synonyms format (`synonyms_all.tsv`)**: `<wg_id>\t<term>\t<expansion>\n` (`*` for global).
- **Auto-discovery (`$AI_CONSOLE_DATA_DIR/rag/daemon.tsv` or `~/.local/share/ai-web-console/rag/daemon.tsv`)**:
  ```tsv
  PORT	18765
  PID	12345
  WG	wg1	/path/to/repo	repo_name
  ```
- **HTTP Endpoints**:
  - `GET /api/health` — uptime, request/reload counts, index latency (`index_us`), workgroup/chunk/bigram counts.
  - `POST /api/search` — line-based body (`WG:`, `KIND:`, `EXCLUDE:`, `TOPK:`, `QUERY:`).
  - `POST /api/stats` — per-workgroup chunk breakdown (`session_chunks`, `doc_chunks`, `code_chunks`, `upload_chunks`).
  - `POST /api/reload` — unmaps old mmaps (`fs_munmap_ro`), re-mmaps corpus & synonyms, rebuilds index.
  - `POST /api/shutdown` — graceful stop.
