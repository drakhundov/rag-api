# rag-api documentation

rag-api answers questions about documents that users upload. It splits them into semantically
coherent chunks, indexes them in a vector store, rewrites each question into several retrieval
queries, fuses the results and has an LLM answer **only** from the retrieved text, citing file and
page. The same engine is available in three front-ends: a terminal mode, a Chainlit web chat and an
HTTP search API with per-app tokens.

State described here: branch `api` at `efe9d1c` (2026-12-14).

## Contents

| Document | What it covers |
|---|---|
| [getting-started.md](getting-started.md) | Install, secrets, the three uv commands, a first API session with `curl` |
| [architecture.md](architecture.md) | Library vs entry points, package map, the `Workspace` service, process model, conventions |
| [pipeline.md](pipeline.md) | How a document becomes chunks and how a question becomes an answer, step by step |
| [configuration.md](configuration.md) | Every key of `config.json`, every environment variable, providers |
| [api.md](api.md) | Endpoints, authentication and token revocation, errors, on-disk layout of apps |
| [storage.md](storage.md) | `JSONDiskStore` and its subclasses, caches, sessions, what lives where on disk |
| [operations.md](operations.md) | Running in the background, logs, troubleshooting |
| [testing.md](testing.md) | Test layout, the offline fixtures, how commits are verified |
| [decisions.md](decisions.md) | Every design decision with its context, the exact reasons and the alternatives rejected |
| [conversation.md](conversation.md) | Chronological record of the work sessions that produced the current state |
| [open-questions.md](open-questions.md) | Known limitations and decisions still open |

## The four goals

Every change has to keep all four working (from the project's working rules):

1. **Library**: `ragsuite` is importable on its own, without side effects at import time.
2. **Chainlit web app**: documents are uploaded in the chat and indexed per chat.
3. **Terminal mode**: choose files, then ask questions.
4. **FastAPI search API**: per-app, stateless signed tokens.

## Reading order

New to the code: getting-started → architecture → pipeline. Changing behaviour: configuration and
the relevant chapter, then decisions.md to see why things are the way they are before changing them.
