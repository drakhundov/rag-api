# Operations

## Running the API in the background

```sh
uv run rag-server start    # detached; waits until /health answers (≤ SERVER.WAIT_TIMEOUT_SECONDS)
uv run rag-server status   # "Server running (pid N) at http://127.0.0.1:8080: healthy"
uv run rag-server stop     # SIGTERM, waits for a clean uvicorn shutdown, removes the PID file
```

- `start` spawns `python src/app_api.py run` in a **new session**, so the server outlives the command
  and the terminal's Ctrl+C. Its stdout/stderr go to `/dev/null`: everything worth keeping is logged.
- The PID is kept in `run/server.pid`. A PID file left by a dead process is detected and removed.
- If the server exits during start-up, `start` reports the exit code and the newest per-run log.
- A second `start` while one is running only reports the running one.

`uv run rag-server` without a command runs in the foreground (Ctrl+C stops it).

## Logs

Every process run writes **one** log file, `logs/<YYYYMMDD>_<HHMMSS>.log`, set up by
`app_bootstrap.init_logs()` ([D-27](decisions.md#d-27)). Each line names its source:

```
2026-12-13 20:37:43 [INFO] uvicorn.access:send:476: 127.0.0.1:52598 - "POST /search HTTP/1.1" 401
2026-12-13 20:37:43 [ERROR] ragsuite.core.credentials:get_secret:25: Environment variable `X` is not set.
```

- Format: `time [LEVEL] logger:function:line: message`. Loggers are named after their module.
- Errors raised through `err.log_and_raise` are attributed to the line that raised them.
- The library itself attaches no handlers; the entry points decide where logs go.
- The API server passes `log_config=None` to uvicorn, so uvicorn's start-up, shutdown and access lines
  land in the same file.
- Known gap: the Chainlit chat process (`app_cl.py`) does not call `init_logs()` yet, so chat-mode
  logs are not written anywhere ([open-questions](open-questions.md)).

## Tracing

With `LANGCHAIN_API_KEY` set, the entry points enable LangSmith tracing (project `RAG`).

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| ``Environment variable `OPENROUTER_API_KEY` is not set.`` | Add the key to `.env` (empty counts as missing) |
| `402 Payment Required` from Hugging Face ("Purchase pre-paid credits…") | The HF account's Inference Provider credits are used up. Embeddings and the HF-routed LLM both draw on them. Switch the provider to `openrouter` or add credits |
| `402` from OpenRouter | Paid model with a zero balance: add credits or use a `:free` model |
| API answers `401 Token revoked` | The app's token was re-issued; use the newest token |
| `rag-server start` says it exited during start-up | Usually `API_TOKEN_SECRET`/`API_ADMIN_KEY` missing; see the newest log |
| Port in use | Chainlit uses 8000, the API 8080 (`SERVER.PORT`) |
| Chroma error about embedding dimension | The index was built with a different embedding model; use a fresh index directory |
| Answers cite garbled Turkish letters (ý, þ, ð) | The PDF's font maps the text to the wrong code page; a parser can't fix it |

## Running a model locally

On an 8 GB Apple-silicon Mac, `gpt-oss-20b` does not fit (its weights alone are ~13 GB); 3–4 B models
at 4-bit (~2.5–3 GB) do, through any OpenAI-compatible local server added as a provider. Local
servers without keys are not supported yet (see [open-questions](open-questions.md)).
