# Search API

FastAPI app built by `ragsuite.api.create_app()` and served by `rag-server`
(`src/app_api.py`, uvicorn) on `SERVER.HOST:SERVER.PORT` (default `127.0.0.1:8080`).
Interactive OpenAPI docs: `http://127.0.0.1:8080/docs`.

## Concepts

- **App**: a client of the API with its own documents and index. Apps never see each other's
  documents. An app has an id (32 hex characters), a name, a token version and a creation time.
- **Admin**: whoever holds `API_ADMIN_KEY`. Only admins create apps and re-issue tokens.
- **Token**: what an app sends on every request (`Authorization: Bearer <token>`).

## Endpoints

| Method & path | Auth | Body | Response |
|---|---|---|---|
| `GET /health` | none | — | `{"status": "ok"}` |
| `POST /apps` | `X-Admin-Key` | `{"name": str}` | `201 {app_id, token, expires_at}` |
| `POST /apps/{app_id}/token` | `X-Admin-Key` | — | `200 {app_id, token, expires_at}`; the app's older tokens stop working |
| `POST /documents` | Bearer | multipart, field `files` (repeatable) | `{"indexed": [names]}` |
| `POST /search` | Bearer | `{"query": str, "top_k": int ≥ 1 \| null}` | `{"results": [chunk]}` |
| `POST /ask` | Bearer | `{"query": str}` | `{"answer": str, "sources": [chunk]}` |

A **chunk** is `{"content": str, "source": str | null, "page": str | null}`; `source` is the name the
file was uploaded under, `page` the printed page label of PDFs (`null` for formats without pages).

`/search` is a plain vector search (no query translation, no LLM call; `top_k` defaults to
`RETRIEVAL.TOP_K`). `/ask` runs the whole pipeline ([pipeline.md](pipeline.md)) and returns the fused
chunks the answer was based on.

## Authentication and revocation

Design chosen by the maintainer on 2026-12-12 ([D-19](decisions.md#d-19)): **signed tokens with
per-app revocation**.

```
token  = JWT (HS256, key API_TOKEN_SECRET) { sub: app_id, ver: token_version, iat, exp }
valid  = signature ok  AND  not expired  AND  ver == apps/<app_id>/app.json["token_version"]
```

| Action | Effect |
|---|---|
| `POST /apps` | Creates the app with `token_version = 1` and returns a token for version 1 |
| `POST /apps/{id}/token` | Raises the app's version (atomic rewrite of `app.json`) and returns a token for it: every older token of **that app** fails with `401 Token revoked` |
| Token older than `SERVER.TOKEN_TTL_SECONDS` (30 days) | `401 Invalid token: Signature has expired` |
| Change `API_TOKEN_SECRET` | Every token of every app becomes invalid |

Why this shape: checking signature and expiry needs no storage, and the only state behind revocation
is one integer per app that already has a directory on disk. Re-issuing a leaked token therefore
revokes only that app, without a token database.

Admin key comparison uses `hmac.compare_digest` (constant time). Both secrets are read when the app
is created, so a server without them refuses to start instead of failing at the first request.

## Errors

| Status | When |
|---|---|
| `401` | Missing/wrong admin key; missing bearer token; bad signature, malformed or expired token (`Invalid token: …`); token of an older version or of a deleted app (`Token revoked`) |
| `404` | `POST /apps/{id}/token` for an unknown or malformed id |
| `400` | Upload in an unsupported format, or a corrupted/encrypted PDF |
| `422` | Request body doesn't match the schema (FastAPI validation) |
| `500` | Anything else, e.g. the LLM/embedding provider failing (missing key, 402 no credits) |

Every error is logged with the line that raised it (see [operations.md](operations.md#logs)).

## Uploads

Each uploaded file is written to a temporary directory under a neutral name that keeps only the
extension (the extension selects the loader), indexed, and deleted. Documents cite the uploaded name
(only its final path component is kept). Allowed formats: `.txt` and `.pdf`.

## Data layout

```
apps/
└── <app_id>/
    ├── app.json      {"app_id", "name", "token_version", "created_at"}
    └── index/        the app's Chroma index
```

Records are written through `JSONDiskStore` (`"x"` when created, `"w"` atomic replace when the token
is rotated). App ids are validated against `[0-9a-f]{32}` before touching the file system.

## Server behaviour

- One `Workspace` per app, opened on its first request and kept while the server runs.
- Endpoints are synchronous functions; FastAPI runs them in its thread pool, so a long `/ask` does not
  block other requests.
- Run it in the background with `rag-server start|status|stop`; see [operations.md](operations.md).

## Limitations

No app deletion endpoint, no eviction of idle workspaces, `/search` needs the LLM key because a
workspace builds its LLM client up front — see [open-questions.md](open-questions.md).
