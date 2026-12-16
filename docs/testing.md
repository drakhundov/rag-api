# Testing

```sh
.venv/bin/pytest                                    # 120 tests
.venv/bin/pytest --ignore=tests/test_doc_loader.py  # 102 tests that need nothing outside the repo
```

`pytest.ini` puts `src/` on the path, so tests import the working tree's code.

## Offline by construction

`tests/conftest.py` has an autouse fixture that, for **every** test ([D-11](decisions.md#d-11)):

- copies the repository's `config.json` into a temporary directory and sets `PROJ_DIR` to it, so
  caches, sessions, logs, indexes and app records are written there, never into the repository;
- registers a `fake` provider whose embedder returns letter-frequency vectors (texts about different
  things get different directions, enough for ranking tests) and selects it;
- sets every provider's `API_KEY_ENV` to a dummy value, so clients can be built without real keys;
- resets the singletons (`load_conf` cache, `DocumentEmbedder`) before and after.

`write_config(proj_dir, SECTION={...})` rewrites the temporary config with overrides; tests that use
it clear the `load_conf` cache.

## Test files

| File | Tests | Covers |
|---|---|---|
| `test_api.py` | 15 | Auth (admin key, bad/forged/expired tokens), upload → search, isolation between apps, `/ask` sources, token rotation, 400 on unsupported uploads, required secrets, TTL |
| `test_app_store.py` | 3 | Record layout, rotation, invalid ids |
| `test_json_disk_store.py` | 20 | Nested keys, `x`/`w` modes, per-call mode, key validation, no file on serialization errors, `keys()` |
| `test_cache_store.py`, `test_session_store.py` | 6 + 6 | TTL, collisions, the class hierarchy |
| `test_workspace.py` | 5 | Cited names, ranking, isolation between workspaces |
| `test_semantic_text_splitter.py` | 6 | Chunk coherence and metadata, cache hits, config-keyed cache, one embedding call per `split()` |
| `test_document_embedder.py` | 4 | Provider backends (OpenRouter settings, HF), batches of `BATCH_SIZE` |
| `test_file_system_reader.py` | 7 | Directory scans; PDFs generated with PyMuPDF: page metadata, page labels, corrupt/encrypted files |
| `test_openai_client.py` | 5 | Context formatting, provider selection, missing-key message |
| `test_config.py`, `test_heuristic_router.py`, `test_query_translators.py`, `test_rrf.py`, `test_chroma_retriever.py` | 6, 5, 3, 4, 4 | Configuration, routing, translators, fusion, index |
| `test_smoke.py` | 3 | Goal checks: every `ragsuite` module imports in a fresh interpreter without reading config, creating files or attaching log handlers; terminal mode loop; Chainlit upload handling |
| `test_doc_loader.py` | 18 | Real PDFs from the gitignored `data/` directory (~14 s) |

## How commits are verified

Commits are kept to one logical change each, and each commit must pass on its **own** tree, not just
the final one. Before committing, the staged tree is extracted to a scratch directory
(`git archive $(git write-tree)`) and the offline suite runs there; an import check confirms the tests
used the extracted code, not the working copy. See [decisions.md](decisions.md#d-30).
