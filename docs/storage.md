# Storage

## What lives where (under the project directory)

| Path | Written by | Contents |
|---|---|---|
| `cache/embeddings/<hash>.json` | `DocumentEmbedder` (via `CacheStore`) | `{"embedding": [...]}` per distinct text |
| `cache/semantic-text-splitter/<hash>.json` | `SemanticTextSplitter` | Splits of one document under one configuration |
| `cache/chroma_index/` | Terminal mode's `Workspace()` | Chroma index shared across terminal runs |
| `sessions/<service>/<timestamp>.json` | Splitter, router, LLM client | One record per decision (splits, route + queries, prompt context + response) |
| `apps/<app_id>/app.json`, `apps/<app_id>/index/` | API | App record and the app's index |
| `logs/<YYYYMMDD>_<HHMMSS>.log` | Every entry point | One log per process run |
| `run/server.pid` | `rag-server start` | PID of the background server |

All of these are gitignored. Chainlit chat indexes live in temporary directories and are removed at
chat end.

## JSON stores (`ragsuite/store/`)

```
JSONDiskStore(root_dir, mode="x")        general store of JSON files
├── ServiceStore(base_dir, svc_id)      files of one pipeline service: <base_dir>/<svc_id>/
│   ├── SessionStore(svc_id)            base = SESSIONS_DIR   record() / load()
│   └── CacheStore(svc_id)              base = CACHE_DIR      set() / get() with TTL, retrieve_all_cache()
└── (used directly by) api.AppStore     root = APPS_DIR       keys "<app_id>/app"
```

Design by the maintainer, 2026-12-13 ([D-26](decisions.md#d-26)).

### `JSONDiskStore`

- **Keys** are relative POSIX paths without extension: `"a/b/c"` is stored as `<root>/a/b/c.json`.
  Missing directories are created on the first write; constructing a store creates nothing.
  Absolute keys and keys with empty, `.` or `..` parts are rejected (`ValueError`).
- **Write modes**, chosen per store (`mode=`) and overridable per call (`dump(..., mode=)`):

  | Mode | Behaviour | Used for |
  |---|---|---|
  | `"x"` (default) | Create only; an existing key raises `FileExistsError` and the file stays as it was | Caches, sessions, new app records: write-once data |
  | `"w"` | Overwrite atomically: write a uniquely named temporary file next to the target, then `os.replace` | App records when a token is rotated |

  The atomic rename means a reader sees the old or the new file, never half of one; the unique
  temporary name keeps concurrent writers from sharing a file.
- Data is serialized **before** any file is created, so non-serializable data raises `TypeError`
  without leaving a truncated file (which mode `"x"` would then refuse to replace).
- `dump(data, key=None)` generates a timestamp key (microsecond resolution) when none is given and
  returns the key used.
- `load(key)` returns the dict or raises (`FileNotFoundError`, `json.JSONDecodeError`);
  `exists(key)`, `delete(key)` (missing is fine), `keys(subdir="")` (sorted `.json` keys of one
  directory, `[]` if it doesn't exist).

### `SessionStore` and `CacheStore`

Both catch and log I/O and serialization errors and report them through their return values, so a
failing cache or log never breaks the pipeline:

- `SessionStore.record(data, session_id) -> bool`; `SessionStore.load(session_id) -> (bool, data | None)`.
  This `load` deliberately overrides `JSONDiskStore.load` with a different contract (maintainer's
  decision 2026-12-14) and reads the file through `super().load()`.
- `CacheStore.set(key, data) -> bool` (a key collision is logged as an error: caches are write-once),
  `CacheStore.get(key) -> (hit, data | None)`; an entry older than `CACHE.TTL_SECONDS` is deleted and
  reported as a miss. A miss is logged at debug level, since it is the normal case for new data.

## Why JSON and not pickle

The cache was switched from pickle to JSON in July 2026 because unpickling executes code from the
file ([D-04](decisions.md#d-04)).

## Known costs

The embedding cache writes one JSON file (~5 KB) per distinct text: indexing a 251-page PDF created
about 2,500 files (13 MB). A denser format (one file per document, or SQLite) is an open option.
