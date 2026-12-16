# Getting started

## Requirements

- Python 3.13 and [uv](https://docs.astral.sh/uv/). The virtual environment lives in `.venv/`.
- An [OpenRouter](https://openrouter.ai) API key for the default configuration (LLM and embeddings
  both go through OpenRouter). Hugging Face can be selected instead (see
  [configuration.md](configuration.md#providers)).

```sh
uv sync            # creates .venv and installs the project (editable) with its dependencies
```

## Secrets

The library never reads `.env`; the entry points load it (variables already set in the environment
win). Create `.env` in the repository root:

```sh
OPENROUTER_API_KEY=sk-or-...      # LLM and embeddings (default providers)
HF_TOKEN=hf_...                   # only if a provider is set to "huggingface"
API_TOKEN_SECRET=...              # API only: signs app tokens; e.g. `openssl rand -hex 32`
API_ADMIN_KEY=...                 # API only: required to create apps and re-issue tokens
LANGCHAIN_API_KEY=...             # optional: enables LangSmith tracing
```

An empty value counts as missing: the first component that needs it fails with
``Environment variable `NAME` is not set.``

> The default LLM, `openai/gpt-oss-20b`, is a paid model on OpenRouter (about $0.03 per million input
> tokens), so the account needs a small balance. With a zero balance, set `LLM.MODEL_NAME` to one of
> OpenRouter's `:free` models. Embedding with `sentence-transformers/all-minilm-l6-v2` costs
> $0.005 per million tokens.

## The three commands

```sh
uv run rag-cli data/text.txt more.pdf     # terminal mode: index the files, then ask questions
uv run rag-chainlit                       # web chat on http://localhost:8000; attach files in the chat
uv run rag-server                         # search API in the foreground on http://127.0.0.1:8080
uv run rag-server start | status | stop   # the same API in the background
```

The older forms still work: `python src/app.py <files...>` and `python src/app.py --cl`.

- **Terminal mode** indexes into the shared index under `cache/chroma_index/` and answers until
  Ctrl+C or Ctrl+D (or the end of piped input).
- **Chainlit** gives every chat its own temporary index, deleted when the chat ends. Answers cite the
  names the files were uploaded under.
- **The API** gives every app its own persistent index under `apps/<app_id>/index/`.

## A first API session

```sh
export API_TOKEN_SECRET=... API_ADMIN_KEY=...   # or put them in .env
uv run rag-server start

# 1. Create an app (admin key) — returns its id and token
curl -s -X POST localhost:8080/apps -H "X-Admin-Key: $API_ADMIN_KEY" \
     -H 'Content-Type: application/json' -d '{"name": "handbook"}'
# {"app_id": "f6e6…", "token": "eyJ…", "expires_at": "2027-01-11T12:39:55Z"}

TOKEN=eyJ…

# 2. Upload documents (multipart field "files", repeatable)
curl -s -X POST localhost:8080/documents -H "Authorization: Bearer $TOKEN" \
     -F files=@data/text.txt -F files=@report.pdf
# {"indexed": ["text.txt", "report.pdf"]}

# 3. Semantic search (no LLM call)
curl -s -X POST localhost:8080/search -H "Authorization: Bearer $TOKEN" \
     -H 'Content-Type: application/json' -d '{"query": "compute capacity", "top_k": 3}'

# 4. Ask (LLM answer with its sources)
curl -s -X POST localhost:8080/ask -H "Authorization: Bearer $TOKEN" \
     -H 'Content-Type: application/json' -d '{"query": "What is planned for compute?"}'

uv run rag-server stop
```

See [api.md](api.md) for every endpoint and the token lifecycle.

## Running the tests

```sh
.venv/bin/pytest                                   # all 120 tests (test_doc_loader.py needs data/ PDFs)
.venv/bin/pytest --ignore=tests/test_doc_loader.py # the 102 offline tests, a few seconds
```

No test needs network access or real keys; see [testing.md](testing.md).
