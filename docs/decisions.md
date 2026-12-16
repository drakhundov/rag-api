# Design decisions

Each entry records **why** the code is the way it is: the situation, the decision, the exact reasons,
what was rejected and what follows from it. "Maintainer" marks decisions the project owner made;
"proposed" marks ones suggested during the work and approved by the maintainer. Dates are when the
decision was made; commits are where it landed.

Index: [library & configuration](#library-and-configuration) · [pipeline](#pipeline) ·
[providers](#providers) · [API & front-ends](#api-and-front-ends) · [storage & logging](#storage-and-logging) ·
[performance](#performance) · [process](#process)

---

## Library and configuration

<a id="d-01"></a>
### D-01 — The library has no side effects at import; entry points own the process

- **When / who**: goal from the start; enforced 2026-11-26 (smoke test) and 2026-12-13 (logging).
- **Context**: `ragsuite` should be usable from other programs, not only from this repo's front-ends.
- **Decision**: importing any `ragsuite` module must not read the configuration, create files or
  attach log handlers. Loading `.env`, configuring logging, printing and argument parsing happen in
  `src/app*.py`.
- **Reasons**: a library that reads files or configures logging on import imposes its choices on the
  host program and fails in places where the files don't exist. Keeping effects in the entry points
  is the only way goal 1 holds.
- **Consequences**: `test_smoke.py` imports every module in a fresh interpreter and asserts that the
  config cache is empty, no directory appeared and no handler was attached. The API therefore builds
  its FastAPI app in a function (`create_app()`, [D-20](#d-20)).

<a id="d-02"></a>
### D-02 — Secrets come only from the environment

- **When / who**: 2026-11-11 (commit 9f7f5f5), maintainer's rule.
- **Context**: `config.py` used to hold the LLM key and load `.env` itself; a `.env` had been pushed
  (it only ever held empty key names, so no key rotation was needed — confirmed 2026-11-23).
- **Decision**: `config.json`/`config.py` never hold secrets. Whoever needs one calls
  `core.credentials.get_secret("NAME")`, which reads the environment. Entry points load `.env`.
  `.env` is untracked.
- **Reasons**: the library must also work where secrets are real environment variables (containers,
  secret managers), and a config file that is committed must never be a place where keys can end up.
  An **empty** value counts as missing because the `.env` template has lines like `HF_TOKEN=`; passing
  an empty key on would fail later with a confusing provider 401 instead of a message naming the
  variable.
- **Consequences**: each component reads only the keys it needs, at construction time.

<a id="d-03"></a>
### D-03 — `config.json` sets everything; no default values in Python

- **When / who**: 2026-11-11, maintainer (part of their layered-config design).
- **Decision**: every tunable lives in `config.json`; signatures use `None` to mean "the configured
  value". Fallback constants in code are removed when found (e.g. embedder fallbacks in `config.py`,
  2026-12-12).
- **Reasons**: one source of truth. With defaults in two places, code and config silently diverge, and
  reading `config.json` no longer tells you what the program does. It also prepares the planned
  layered config (a locked global file plus a user layer on top).
- **Consequences**: adding a setting means adding a key to `config.json` (and the dataclass in
  `config.py`); the tests copy the real `config.json`, so a missing key fails the tests.

<a id="d-12"></a>
### D-12 — Repository hygiene: `.env` untracked, CLAUDE.md local

- **When / who**: 2026-11-23, maintainer.
- **Decision**: stop tracking `.env`; ignore editor files and the assistant's instruction file
  (CLAUDE.md stays local and gitignored; the planned commit adding it was dropped).
- **Reasons**: secrets files must not be versioned ([D-02](#d-02)); CLAUDE.md holds the maintainer's
  personal working rules, not project documentation.

<a id="d-13"></a>
### D-13 — Installable package with a `src/` layout

- **When**: 2026-12-08 (commit 5255a78), extended 2026-12-14 ([D-22](#d-22)).
- **Decision**: setuptools build system; packages discovered under `src/`.
- **Reasons**: before this the project could not be built or installed, so the library could not be
  used anywhere else (goal 1). At first only `ragsuite*` was packaged ("only the library is packaged;
  src/app*.py are the application's entry points"); [D-22](#d-22) later added the entry modules so the
  uv commands can import them.

---

## Pipeline

<a id="d-04"></a>
### D-04 — JSON instead of pickle for caches

- **When**: July 2026 (commit ec64c89).
- **Reasons**: unpickling executes code contained in the file, so a tampered cache file is code
  execution. JSON can only produce data.
- **Consequences**: cached values must be JSON-serializable; documents are cached as
  `{page_content, metadata}`.

<a id="d-05"></a>
### D-05 — One process-wide embedder

- **When**: 2026-11-11 (commit 9f7f5f5).
- **Context**: embeddings were created separately in two places, and only one of them used the cache.
- **Decision**: `DocumentEmbedder` is a thread-safe singleton built from `EMBEDDER` in `config.json`,
  with the cache inside it.
- **Reasons**: the splitter, the vector store and query embedding must use the **same** model, or the
  distances between their vectors are meaningless; a singleton rules out a mismatch within a process.
  The lock exists because Chainlit indexes uploads in worker threads, so two threads could otherwise
  build two instances.

<a id="d-06"></a>
### D-06 — Chunk ids are content hashes; the index upserts

- **When**: 2026-11-26 (commit f177b3b).
- **Context**: re-indexing the same file added its chunks again, so the same text was retrieved
  several times and crowded out other results.
- **Decision**: each chunk's id is the SHA-256 of its content and metadata; Chroma upserts by id.
- **Reasons**: the same chunk always gets the same id, so indexing is idempotent.
- **Consequences**: an *edited* file gets new ids and its old chunks remain (delete-by-source is open).

<a id="d-07"></a>
### D-07 — The split cache is keyed by document **and** configuration

- **When**: 2026-11-26 (commit 8a13a72).
- **Reasons**: keyed by document alone, changing `BUFFER_SIZE` or the percentile kept returning the
  old splits forever (the cache never overwrites). Including the configuration makes a change miss.

<a id="d-08"></a>
### D-08 — Reciprocal rank fusion identifies chunks by id or content hash

- **When**: 2026-11-26 (commit 29b58d8).
- **Reasons**: fusion must recognise the same chunk returned by different queries. Python object
  identity doesn't work (each retrieval returns new objects); the vector-store id does, and a content
  hash covers documents without one.

<a id="d-09"></a>
### D-09 — Query translators keep order when de-duplicating; HyDE stays whole

- **When**: 2026-11-26 (commit cf020a9).
- **Reasons**: `list(set(...))` returned queries in arbitrary order, making routing results
  non-reproducible. HyDE's output is one hypothetical *passage*; splitting it into lines, like the
  list-producing translators, turned it into fragments that no longer resemble a document.

<a id="d-10"></a>
### D-10 — The model gets the context as text with source and page

- **When**: 2026-12-08 (commit bc404fd).
- **Context**: the prompt received the Python `repr` of a list of `Document` objects.
- **Reasons**: the system prompt asks the model to cite pages (`p.X`); it can only do that if each
  chunk is visibly headed by its file and page, and `repr` noise wastes tokens.

<a id="d-11"></a>
### D-11 — Every test runs in a temporary project with a fake embedder

- **When**: 2026-11-26 (commit 55763f6).
- **Reasons**: tests wrote caches and indexes into the repository and needed network access and real
  keys. A temporary `PROJ_DIR` per test isolates them from each other and from the repo; the fake
  embedder makes them deterministic and offline. ([testing.md](testing.md))

---

## Providers

<a id="d-14"></a>
### D-14 — A `PROVIDERS` table; key variables named after the provider

- **When / who**: 2026-12-12 (commit 0170838); variable naming is the maintainer's decision.
- **Context**: the first real run failed with **402 Payment Required** on both the embedder and the
  LLM: the Hugging Face account's Inference Provider credits were used up. Also, the LLM key was read
  from `OPENAI_API_KEY` although it was sent to Hugging Face's router and therefore had to hold an HF
  token.
- **Decision**: `config.json` defines `PROVIDERS` (each with `BASE_URL` and `API_KEY_ENV`, the *name*
  of the variable holding its key). `LLM.PROVIDER` and `EMBEDDER.PROVIDER` each pick one. OpenRouter
  became the default for both. Keys are named after their provider (`OPENROUTER_API_KEY`, `HF_TOKEN`);
  `OPENAI_API_KEY` is reserved for OpenAI's own API.
- **Reasons**:
  - Both services expose OpenAI-compatible chat APIs, so one client class (`OpenAIClient`) serves both;
    only URL and key differ. A new compatible service is a config entry, not code.
  - Naming a variable after the client library (OpenAI SDK) rather than the service that checks it
    was misleading, and it made it impossible to keep keys for two providers side by side.
  - Storing the variable *name* keeps [D-02](#d-02): config.json still never holds a secret.
  - The maintainer chose `OPENROUTER_API_KEY` (rather than e.g. `OPEN_ROUTER_API_KEY`) because it is
    the spelling OpenRouter and the tools that support it use.
- **Rejected**: buying HF credits (no code change, but no choice of provider either); a separate
  client class per provider (unnecessary while all speak the OpenAI protocol).
- **Consequences**: switching providers may require switching model names (they are provider
  specific); keyless local servers are not supported yet (`get_secret` requires a key).

<a id="d-15"></a>
### D-15 — OpenRouter embeddings: plain texts in, float vectors out

- **When**: 2026-12-12.
- **Decision**: the OpenRouter embedder is LangChain's `OpenAIEmbeddings` with
  `check_embedding_ctx_length=False` and `model_kwargs={"encoding_format": "float"}`.
- **Reasons** (checked in the installed `openai`/`langchain_openai` sources):
  `check_embedding_ctx_length=True` (the default) tokenizes texts with OpenAI's tokenizer and sends
  **token ids**, which only OpenAI's own models understand. The OpenAI SDK requests base64-encoded
  vectors unless `encoding_format` is given, and not every compatible server supports that; floats
  are what all of them return.

<a id="d-16"></a>
### D-16 — Keep the same embedding model when switching to OpenRouter

- **When**: 2026-12-12.
- **Reasons**: OpenRouter serves `sentence-transformers/all-minilm-l6-v2`, the model already
  configured on Hugging Face, at $0.005 per million tokens. Same model means the same 384-dimensional
  vectors, so existing indexes stay valid (every index uses Chroma's default collection, which cannot
  hold vectors of two dimensions).

<a id="d-17"></a>
### D-17 — No local gpt-oss on the development machine

- **When**: 2026-12-12.
- **Context**: the maintainer asked whether gpt-oss is free on Hugging Face and whether a MacBook Air
  M1 can run it.
- **Findings**: the weights are free (Apache-2.0); *hosted* inference on HF is billed per token from
  credits (free accounts get a small monthly allowance). The machine has **8 GB** RAM and ~15 GB free
  disk; gpt-oss-20b needs ~16 GB (weights ~13 GB in MXFP4), and macOS leaves a model ~4–5 GB of the
  unified memory on 8 GB. It would swap to SSD or not load at all.
- **Decision**: use a hosted OpenAI-compatible provider (D-14). A local 3–4 B model at 4-bit stays an
  option through a local OpenAI-compatible server once keyless providers are supported.
- **Note**: OpenRouter offered **no** free gpt-oss-20b at the time (checked against its model list);
  it is paid but cheap (~$0.03 / M input tokens). Free alternatives are its `:free` models.

---

## API and front-ends

<a id="d-18"></a>
### D-18 — Front-ends share a `Workspace` in process, not over HTTP

- **When**: 2026-12-12 (commit dabb325). The maintainer asked for the CLI and Chainlit to reuse the
  server logic "if it is better architecturally".
- **Decision**: extract `ragsuite.service.Workspace` (one index + its engine; `add_files`, `search`,
  `ask`). Terminal mode, each Chainlit chat and each API app use one; `build_rag_engine` moved there
  from the entry-point module.
- **Reasons**: calling the API over HTTP from the CLI would make the CLI depend on a running server
  and add a network hop to every question, for no gain: all three run on the same machine with the
  same code. Sharing the service in process gives one implementation of "index these files / answer
  this" with three thin adapters.
- **Consequences**: front-ends differ only in where their index lives and how long it lives
  ([architecture.md](architecture.md#the-workspace-service)).

<a id="d-19"></a>
### D-19 — Signed app tokens with per-app revocation

- **When / who**: 2026-12-12, **maintainer**, choosing among three options.
- **Options presented**:
  1. Signed JWTs + per-app revocation through a version number in the app record, admin-guarded app
     creation (**chosen**).
  2. Signed JWTs, revocation only by rotating the server secret (logs out every app).
  3. No auth for now, localhost only.
- **Decision**: `POST /apps` requires `X-Admin-Key`; tokens are HS256 JWTs signed with
  `API_TOKEN_SECRET` carrying `{sub: app_id, ver, iat, exp}`; a request is valid only if `ver` equals
  the app's current `token_version`; `POST /apps/{id}/token` raises it.
- **Reasons**: the goal asked for *stateless signed* tokens, and signature + expiry need no storage.
  Pure statelessness, though, can only revoke everyone at once. One integer per app, stored in the
  directory the app has anyway, buys per-app revocation without a token database. Admin-guarded
  creation keeps strangers from creating apps (and spending the LLM budget).
- **Consequences**: changing the secret still revokes all tokens (an emergency lever); revoked tokens
  get `401 Token revoked`; tokens expire after `SERVER.TOKEN_TTL_SECONDS` (30 days).

<a id="d-20"></a>
### D-20 — The API is built by `create_app()`, which reads its secrets up front

- **Reasons**: a module-level `app = FastAPI(...)` would read the configuration and secrets on import,
  violating [D-01](#d-01). Reading `API_TOKEN_SECRET`/`API_ADMIN_KEY` in `create_app()` makes a
  misconfigured server fail at start-up instead of on its first request. Workspaces are opened lazily
  per app and kept (a lock prevents two threads opening the same one).

<a id="d-21"></a>
### D-21 — Where the API lives

- **Decision**: the FastAPI app is in `src/ragsuite/api/server.py` (the existing stub the maintainer
  pointed to); the process entry point is `src/app_api.py`.
- **Reasons**: the library/entry-point split ([D-01](#d-01)): `server.py` is library code (importable,
  testable with FastAPI's test client), while starting uvicorn, loading `.env` and logging are
  entry-point work, and entry points are named `src/app*.py`.

<a id="d-22"></a>
### D-22 — Commands via `[project.scripts]`; entry modules are packaged

- **When**: 2026-12-12.
- **Decision**: `rag-cli`, `rag-chainlit` and `rag-server` are console scripts, run with
  `uv run <name>`; `src/app*.py` are listed as `py-modules` so the scripts can import them.
- **Reasons**: uv has no task runner of its own; console scripts are the standard mechanism and work
  in any installed environment, not only with uv.

<a id="d-23"></a>
### D-23 — Background server: PID file, new session, health check; port 8080

- **When**: 2026-12-12.
- **Decision**: `rag-server start` spawns `app_api.py run` in a new session, records its PID in
  `RUN_DIR/server.pid`, and polls `/health` until it answers or `SERVER.WAIT_TIMEOUT_SECONDS` pass;
  `stop` sends SIGTERM and waits. The API listens on 8080.
- **Reasons**: a new session keeps the server alive after the command returns and shields it from the
  terminal's Ctrl+C; the PID file lets `status`/`stop` find it and detect stale files; polling health
  means `start` reports success only when the server really serves. Port 8080 because Chainlit's
  default is 8000 and both may run at once (found when testing both).
- **Rejected**: documenting `nohup … &` (no status, no clean stop, no failure report).

<a id="d-24"></a>
### D-24 — Chainlit is started as `python -m chainlit`, from the project root

- **Reasons**: `-m` uses the same interpreter as the launcher, so it doesn't depend on a `chainlit`
  executable being on `PATH`. Chainlit reads `.chainlit/config.toml` from its working directory;
  setting `cwd` to the project root removed the old requirement to launch from the repository root.

<a id="d-25"></a>
### D-25 — `RAGEngine.answer()` returns the answer **with** its sources

- **Reasons**: `/ask` should return the chunks an answer was based on, so a client can show or verify
  them. `answer()` returns `Answer(text, sources)`; the old `generate_answer()` returning only text was
  removed rather than kept as an unused wrapper.

<a id="d-32"></a>
### D-32 — Uploads: neutral stored names, cited original names; bad files are 400

- **Reasons**: storing uploads under `<index><extension>` avoids trusting client-supplied file names on
  the file system (only the extension is kept, because it selects the loader); answers still cite the
  uploaded name. Unsupported formats and malformed PDFs raise `ValueError`
  (`DocumentFormatError` is one), which the API maps to `400`, a client error, while provider failures
  stay `500`.

---

## Storage and logging

<a id="d-26"></a>
### D-26 — One general JSON store, with a service layer on top

- **When / who**: 2026-12-13, **maintainer's design**; commit 27f65b9.
- **History**: the API's `AppStore` was first written with its own file handling, because the existing
  `JSONDiskStore` could only create files (`"x"`), wrote in place (not atomic), forced a
  `<base>/<svc_id>/<data_id>.json` layout and created directories when constructed. The maintainer
  asked why it didn't reuse `JSONDiskStore`; the honest answer was that those were reasons to *extend*
  it, not to duplicate it, and the duplication should have been flagged.
- **Decision** (maintainer): make `JSONDiskStore` general — a root directory, keys as relative paths,
  a write mode chosen per store, `"x"` by default — and move the service vocabulary (`svc_id`) into a
  child class. The maintainer chose a shared intermediate `ServiceStore` that `SessionStore` and
  `CacheStore` inherit from (over each inheriting `JSONDiskStore` directly). `AppStore` uses
  `JSONDiskStore` directly with keys `<app_id>/app`.
- **Reasons**: one persistence layer instead of two; app records are the first data that must be
  *updated*, which needs an overwrite mode and atomic replacement (a token check must never read half
  a record); `"x"` stays the default because caches and sessions are write-once and `"x"` protects
  them from silent overwrites; creating nothing at construction removes a side effect (a lookup of an
  unknown app used to be able to create its directory).
- **`SessionStore.load`** (maintainer, 2026-12-14): it was briefly renamed to `get` because, as a
  subclass, its `(bool, data)` `load` overrides `JSONDiskStore.load(key) -> dict` with a different
  contract. The maintainer reverted the rename and kept `load`; it reads the file through
  `super().load()` so it doesn't call itself.

<a id="d-27"></a>
### D-27 — One log file per run, and every line says where it came from

- **When / who**: 2026-12-13, approved by the maintainer; commit a9ccf90.
- **Context**: the maintainer's `init_logs()` writes `logs/<date>_<time>.log` per run, but every run
  also wrote `logs/ragsuite.log` (a rotating handler that `load_conf()` attached to the `ragsuite`
  logger, added on 2026-11-11), and the API's background server wrote a third file, `server.out`.
  The per-run log didn't show where lines came from.
- **Decision**:
  - the library attaches no handlers (`ragsuite.log` removed);
  - the per-run format became `time [LEVEL] logger:function:line: message`;
  - `err.log_and_raise` logs with `stacklevel=2`;
  - uvicorn runs with `log_config=None`, the background server's stdout/stderr are discarded, and
    `server.out` is gone.
- **Reasons**:
  - Every `ragsuite.*` record propagated to both handlers, so it was written twice; and by Python
    convention the *application* decides where logs go, not the library.
  - `%(name)s` is the module path (all loggers use `getLogger(__name__)`), so adding name, function
    and line pinpoints the source.
  - Every error logged through the helper was attributed to `log_and_raise:6`, and because the
    exception is logged *before* it is raised its traceback is empty; `stacklevel=2` attributes the
    record to the caller.
  - uvicorn configures its own loggers with `propagate=False`, which is why its lines never reached
    the per-run log and needed `server.out`; with `log_config=None` they propagate to the root logger.
- **Known gap**: the Chainlit chat runs in its own process that doesn't call `init_logs()`, so chat
  logs are not written ([open-questions](open-questions.md)).

---

## Performance

<a id="d-28"></a>
### D-28 — PDFs are read with PyMuPDF, not pypdf

- **When**: 2026-12-13, approved by the maintainer; commit f20fd04.
- **Measurement** (offline, fake embedder, `data/anayasa.pdf`, 251 pages): parsing took **27.6 s**,
  splitting 0.9 s — the slowness was the parser, not chunking. Profiling showed pypdf's pure-Python
  content-stream tokenizer reading ~800,000 PDF objects for 40 pages: the file draws its text glyph
  by glyph inside form XObjects (~20,000 operators per page, ~0.11 s per page).
- **Decision**: load PDFs with PyMuPDF (`pymupdf==2.2`), keeping the page metadata (`page`,
  `page_label`) the rest of the code reads.
- **Reasons**:
  - PyMuPDF parsed the same file in **1.5 s** (~19×); the loader tests went from ~5 min to ~14 s.
  - Text quality: pypdf reconstructs words from glyph positions and produced `"K a n u n l a r ý n"`
    (a space between letters; 535k characters instead of 307k). That inflates what is embedded, breaks
    sentence splitting and hurts retrieval. PyMuPDF groups glyphs into words.
  - The OCR helper (`utilities/pdf.py`) already wanted PyMuPDF (it imported the wrong `fitz` package).
- **Rejected**: pypdfium2 (fast, Apache/BSD license) was offered as the alternative. PyMuPDF was
  recommended first because the TODO already planned it for the OCR helper (which renders pages with
  it), and the maintainer approved replacing pypdf after being told about its license.
- **Consequences**: PyMuPDF is **AGPL-3.0** — relevant if the API is offered to others as a hosted
  service. pypdf stays a dependency (the OCR helper assembles its output with it). The Turkish
  characters in that particular PDF are still wrong (ı/ş/ğ come out as ý/þ/ð) because its font maps
  them to the wrong code page; no parser can fix that.

<a id="d-29"></a>
### D-29 — Embeddings are sent in batches

- **When**: 2026-12-13, approved by the maintainer; commit efe9d1c.
- **Context**: the splitter embedded each document separately and a PDF is one document per page, so
  the 251-page file meant 226 sequential embedding requests.
- **Decision**: `split()` embeds the windows of all documents in one call; `DocumentEmbedder` sends at
  most `EMBEDDER.BATCH_SIZE` (128) texts per request and caches each batch on arrival.
- **Reasons**: network round trips dominate once parsing is fast (226 → 18 requests for that file); a
  size limit keeps each request bounded; caching per batch means a failure part-way loses only the
  current batch.
- **Not done**: a denser embedding cache (one file per text costs ~2,500 files for that PDF).

---

## Process

<a id="d-30"></a>
### D-30 — Commit and history practices

These follow the maintainer's working rules:

- **One logical change per commit**, each passing the tests **on its own tree**. Files touched by
  several changes are staged in intermediate versions (`git hash-object -w` + `git update-index`),
  never with `git stash` (which would sweep up untracked work in progress), and each staged tree is
  tested in isolation before committing.
- **Explain, then wait for approval** before each commit; pushing needs its own approval. Pushed
  commits are never rewritten; unpushed ones may be amended when the maintainer asks.
- **No assistant attribution** in commit messages. Earlier commits carried `Co-Authored-By` trailers;
  they were stripped before pushing, with a backup branch kept until the rewritten history was
  checked (the backup was deleted on 2026-12-12 after confirming its only content difference was the
  intentionally removed config fallbacks, [D-03](#d-03)).
- Examples of history edits on unpushed commits: commit 6623d41's message claimed `app_cl` imports
  `app` (only the tests do) and was reworded before pushing; the `SessionStore.load` rename was folded
  back into the store commit ([D-26](#d-26)). Both were rebuilt with `git commit-tree` from the existing
  trees, so only the intended commit changed.

<a id="d-31"></a>
### D-31 — `app_composition.py` → `app_bootstrap.py`

- **When / who**: 2026-12-14, **maintainer** (renamed it themselves).
- **Reasons**: the name came from `build_rag_engine`, the place where the app was *composed*; that
  moved to `Workspace` ([D-18](#d-18)). What remains is start-up code (load `.env`, `init_logs`,
  `setup_langsmith`), which "bootstrap" describes; the `app_` prefix groups it with the entry points.
