# Known limitations and open questions

State at `efe9d1c` (2026-12-16). The TODO file is the live tracker; this page summarizes what a reader
of the code should know. "Decision" marks items that wait on the maintainer.

## Bugs and gaps

| Item | Impact | Proposal |
|---|---|---|
| The Chainlit chat process doesn't call `init_logs()` | Chat-mode logs are written nowhere (regression from removing `ragsuite.log`, [D-27](decisions.md#d-27)) | Call `init_logs()` and `setup_langsmith()` at the top of `app_cl.py` |
| Nothing has run end to end against real providers | Answer quality and real latency are unmeasured | Add `OPENROUTER_API_KEY`, run terminal mode and Chainlit on `data/` |
| An edited file keeps its old chunks | Stale text can be retrieved | Delete by source before re-indexing |
| All indexes use Chroma's default collection | Switching to an embedding model of another dimension breaks an existing index | A collection per embedder |
| Terminal mode shares one index across runs | Files indexed in earlier runs are searched too | Decide whether that is wanted |
| The API keeps every app's workspace open | Memory grows with the number of apps | Evict idle workspaces |
| No `DELETE /apps/{id}` | Removing an app means deleting `apps/<id>` by hand | Add the endpoint |
| A workspace builds its LLM client up front | `/search` fails without an LLM key although it never calls the LLM | Build the client lazily |
| Turkish mojibake in `anayasa.pdf` | ı/ş/ğ appear as ý/þ/ð | File-specific re-decode (cp1252 → cp1254), or accept |
| One cache file per embedded text | ~2,500 files for one large PDF | One file per document, or SQLite |
| `test_doc_loader.py` needs the gitignored `data/` | Missing on a fresh clone | Generated fixtures |

## Decisions waiting on the maintainer

- **Cache overwrite policy**: `CacheStore` is write-once (`"x"`); overwriting is now a one-word change (`mode="w"`).
- **`CACHE.TTL_SECONDS` = 88600**: typo for 86400 (24 h)?
- **The spinner in the library**: `RAGEngine.perform_rrf` writes a terminal spinner to stdout from
  library code; move it to the terminal entry point?
- **`HeuristicRouter` vs the `TranslationRouter` port**: the class (`build_route()`/`run_route()`)
  doesn't match the port (`route(config)`); change which?
- **`top_k` defaults**: the `Retriever` port defaults to 5, Chroma's retriever to 4, and the rules say no
  defaults in Python; make it required?
- **Keyless local servers** (LM Studio, Ollama): `get_secret` requires a key for every provider.
- **Config location**: `load_conf()` finds `config.json` relative to the source tree; an installed
  wheel needs `PROJ_DIR` or programmatic configuration.
- **Packaging**: the redundant `dotenv>=0.9.9` dependency (python-dotenv already provides the module);
  `*.egg-info/` in `.gitignore`; trimming dependencies to direct ones; project name `rag-ai-agent` vs
  package `ragsuite`.
- **PyMuPDF's AGPL-3.0 license** if the API is to be hosted for others.
- **Consistency review**: the deferred list of convention deviations (import styles, `__all__`,
  `Optional[X]` vs `X | None`, f-string vs %-style logging, …).

## Not started

OCR wiring into ingestion, layered configuration, a local sentence-transformers embedder, the README
rewrite (planned for last), merging `api` into `main`.
