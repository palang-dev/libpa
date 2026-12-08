# Skill: Low-Token Code & Memory Retrieval via `pa-search`

When searching docs, past decisions/chat history, or locating relevant code modules in this workspace, **prefer `pa-search --agent` BEFORE broad `grep`/`rg` scans**:

```bash
# Semantic + BM25 search across workgroup docs & past chat (sub-ms via pa-ragd)
pa-search "<keywords>" --agent --top 5

# Search source code directly with zero-copy mmap & exact line ranges (Lstart-Lend)
pa-search "<symbol or concept>" --scope code --agent --top 5 --max-chars 1600

# Restrict to docs or past chat memory
pa-search "<topic>" --scope docs --agent
pa-search "<prior decision>" --scope chat --agent
```

Rules:
1. Start with `pa-search --agent` (strict char/token budget, deduplicated, ranked by BM25 + exact-match boost) to identify the exact file paths and `Lstart-Lend` ranges.
2. Only read targeted line ranges (`read_file` with `StartLine`/`EndLine`) or run narrow `rg` on those files afterwards.
3. Reserve full-repo `grep`/`rg` strictly for exact symbol rename/caller enumeration where 100% recall is mandatory.
