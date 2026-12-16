# Architecture

## Two layers

```
src/
├── ragsuite/            the library: importable alone, no side effects at import, never reads .env
└── app*.py              the application: entry points that load .env, set up logging and run a front-end
```

| Entry module | Role |
|---|---|
| `src/app.py` | Terminal mode (`rag-cli`) and the launcher of Chainlit (`rag-chainlit`, `--cl`) |
| `src/app_cl.py` | The Chainlit app itself (Chainlit runs this file in its own process) |
| `src/app_api.py` | The API server (`rag-server run/start/stop/status`) |
| `src/app_bootstrap.py` | Start-up code shared by the three: loads `.env` on import, `init_logs()`, `setup_langsmith()` |

Why the split: the library must be usable from other programs (goal 1), where deciding where logs go,
which `.env` to read or what to print is the host program's business. Everything with process-wide
effects therefore lives in the entry points ([decisions D-01, D-02, D-27](decisions.md)).

## Package map (`src/ragsuite/`)

| Package | Contents | Role |
|---|---|---|
| `core/` | `config.py`, `credentials.py`, `ports.py`, `types.py` | Configuration loader, secret lookup, Protocols, shared types |
| `ingestion/` | `FileSystemReader`, `SemanticTextSplitter`, `document_formats` | Files → `Document`s → semantic chunks |
| `embedding/` | `DocumentEmbedder` | The one process-wide embedder (provider registry, batching, cache) |
| `vectorstore/` | `ChromaDocumentRetriever` | Chroma index: add chunks (upsert by content hash), retrieve top-k |
| `query_translation/` | Identity, Multi-query, HyDE, Decomposition, Step-back translators | Rewrite one question into several retrieval queries |
| `routing/` | `HeuristicAnalyzer`, `HeuristicRouter` | Decide which translators a question needs, run them |
| `engine/` | `RAGEngine` | Route → retrieve per query → reciprocal rank fusion → generate |
| `llm/` | `OpenAIClient` | Chat model behind any OpenAI-compatible endpoint (OpenRouter, HF router) |
| `service/` | `Workspace` | One index + its engine: `add_files`, `search`, `ask`. Used by every front-end |
| `api/` | `server.create_app`, `AppStore`, `tokens` | The FastAPI app, app records, JWT tokens |
| `store/` | `JSONDiskStore`, `ServiceStore`, `SessionStore`, `CacheStore` | JSON persistence |
| `utilities/` | `err`, `cli`, `docutils`, `hashing`, `string`, `vector`, `pdf` | Helpers (error logging, spinner, hashing, cosine distances, OCR helper) |

## The `Workspace` service

`ragsuite.service.Workspace` is the seam between front-ends and the pipeline. A workspace is one
vector index plus the `RAGEngine` that answers from it:

```python
workspace = Workspace(index_dir)          # None → CHROMA_INDEX_DIR from config.json
workspace.add_files({"/tmp/a1b2.pdf": "report.pdf"})   # stored path → name to cite
workspace.search("query", top_k=4)        # plain vector search, no LLM call
workspace.ask("question")                 # Answer(text, sources)
```

| Front-end | Workspace it uses | Lifetime |
|---|---|---|
| Terminal mode | `Workspace()` over `cache/chroma_index/` | Persistent, shared across runs |
| Chainlit | One per chat, over a `TemporaryDirectory` | Opened on the first upload, deleted at chat end |
| API | One per app, over `apps/<app_id>/index/` | Persistent; opened on first use, kept while the server runs |

The front-ends call the workspace **in process**; the CLI and Chainlit do not talk to the API over
HTTP ([D-18](decisions.md#d-18)).

## Process model

```
rag-cli ───────────── one process: index files, prompt loop

rag-chainlit ──┬───── launcher process (app.main_chainlit): init_logs, then
               └──► python -m chainlit run src/app_cl.py   (child process, cwd = project root)
                       one Workspace per chat, work runs in threads (anyio.to_thread)

rag-server start ──► python src/app_api.py run   (detached: new session, stdout/stderr → /dev/null)
                       PID in run/server.pid; uvicorn logs into the child's per-run log
rag-server stop  ──► SIGTERM to that PID, wait, remove the PID file
```

Chainlit always runs from the project root because `.chainlit/config.toml` is read from the working
directory; the launcher sets `cwd` so it works from anywhere ([D-24](decisions.md#d-24)).

## Ports (Protocols)

`core/ports.py` defines the seams; implementations say so with a `# Interface: ports/<Name>` comment.

| Port | Signature | Implemented by |
|---|---|---|
| `LLMClient` | `generate(prompt_templ, query, context_docs) -> ResponseStr` | `OpenAIClient` |
| `Retriever` | `retrieve(query, top_k) -> List[Document]` | `ChromaDocumentRetriever` |
| `Splitter` | `split(docs) -> List[Document]` | `SemanticTextSplitter` |
| `QueryTranslator` | `translate(ctx) -> QueryList` | the five translators |
| `TranslationRouter` | `route(config) -> TranslationRoute` | *(marker on `HeuristicRouter`, which doesn't match it yet — see [open-questions](open-questions.md))* |

`DocumentEmbedder` implements LangChain's `Embeddings` interface rather than a project port.

## Code conventions

These are the project's working rules; code that deviates is listed in the TODO's consistency review
rather than silently changed.

- **Cross-package imports go through the package `__init__`**: `from ragsuite.store import JSONDiskStore`.
  Within a package, import the module directly (avoids circular imports through a half-initialised `__init__`).
- **Errors** are raised through `err.log_and_raise(logger, Exc(...))`, so every error is logged. It logs
  with `stacklevel=2`, so the log line names the function and line that raised it.
- **Secrets** come only from the environment via `core.credentials.get_secret("NAME")`.
- **Configuration**: `config.json` sets every value; Python code holds no default values. `None` in a
  signature means "use the configured value".
- **Loggers**: `logger: logging.Logger = logging.getLogger(__name__)` at module top. The library never
  attaches handlers.
- **Module names**: one-class modules are named after the class (`FileSystemReader.py`); modules with
  several items are snake_case (`document_formats.py`, `tokens.py`).
