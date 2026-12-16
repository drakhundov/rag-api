# Working sessions

How the current state came about, in order. The work is done in sessions between the maintainer and
an AI coding assistant (Claude, in Claude Code). Sessions before 2026-12-12 are **reconstructed from
the TODO tracker and the commit history**; the session of 2026-12-12 to 2026-12-16 is recorded from
the conversation itself. Decisions referenced as D-xx are explained in [decisions.md](decisions.md).

Working rules that shaped every session (from the maintainer's instructions to the assistant):
a question gets an answer, not an edit; code changes only when asked; the TODO file is the task
tracker; deviations from the code conventions are reported, not silently "fixed"; one logical change
per commit, explained first and approved; never stash; no assistant attribution in commits.

---

## Before December (reconstructed)

- **June–September 2026** — the maintainer builds the project: uv setup, `src/ragsuite` layout, JSON
  caches instead of pickle (D-04), `SessionStore`, `CacheStore` with TTL, the config module, the
  OpenAI client, a document loader; on 2026-09-06 the library is split into focused packages and
  every error is logged before being raised.
- **2026-11-09 to 11-11 — "Part A: commit existing work."** Uncommitted work is committed in logical
  pieces: the legacy `chain/` package is removed; entry points move to `src/` with per-chat uploads in
  Chainlit; `DocumentEmbedder` becomes the one embedder (D-05) and secrets leave the config (D-02);
  the `LLM` config section replaces `ROUTER_URL`. Decisions of 2026-11-11: only one LLM key variable
  (later superseded by D-14); the maintainer's layered-config design and the rule "no default values in
  Python" (D-03). A consistency review lists code that deviates from the conventions, deferred for a
  joint review.
- **2026-11-23** — `.env` untracked (it only ever held empty names, so no key rotation was needed);
  CLAUDE.md stays local (D-12). The maintainer fixes a `QueryList` merge bug themselves.
- **2026-11-26 — sweep.** A pass over the whole library fixes the bugs blocking a real query and the
  stale tests: tests run in a temporary project with a fake embedder (D-11); pipeline parameters move
  to `config.json`; the routing call path is fixed; translators keep order and HyDE stays whole (D-09);
  the split cache is keyed by configuration (D-07); content-hash chunk ids (D-06); RRF by id/hash (D-08);
  the model gets readable context (D-10); smoke tests for the four goals. The full pipeline runs end
  to end with the network faked. Open questions from the sweep are listed in the TODO.
- **2026-12-08** — the sweep is committed as 18 commits at the maintainer's request, unpushed.
  Assistant attribution trailers are stripped from the history, with a backup branch kept.

---

## 2026-12-12 to 2026-12-16 (this record)

### 1. Status and history housekeeping
- **"What's left to do according to the TODO?"** — summary: review of the 18 local commits, one known
  wrong commit message, empty `.env` keys, the Part B milestone (a real Q&A run), Part C/D, and nine
  open questions from the sweep.
- **"Fix the wrong commit, then push."** — the message of 6623d41 claimed `app_cl` imports `app`; only
  the tests do. Per the rules, the new wording was shown first and approval requested.
- **"You can delete the backup branch if it's safe."** — the branch's three commits were compared tree
  by tree with their counterparts: two identical, one differing only by Python fallback defaults that
  had been removed on purpose (D-03). Safe; deleted.

### 2. First real run: no credits
- **"Is it ready to use?"** — no: tests pass, but nothing had ever run against a real model, the keys
  were empty and the API didn't exist.
- **"Try to run it and fix the errors."** — the run got as far as the first HTTP call: Hugging Face
  answered **402 Payment Required** for the embedder, and separately for the LLM. Not a code bug — the
  account's Inference Provider credits were used up.
- **"Isn't gpt-oss free on HF?"** — the weights are free; hosted inference is billed from credits.
- **"Can a MacBook Air M1 run gpt-oss?"** — the machine has 8 GB RAM; gpt-oss-20b needs ~16 GB. No
  (D-17). A correction followed: OpenRouter turned out to have **no** free gpt-oss-20b at the time,
  contrary to what the assistant had first suggested.

### 3. OpenRouter as a provider
- **"Write OpenRouter capability along with HF and make it configurable."** — the `PROVIDERS` table
  (D-14), the OpenRouter embedder with the two compatibility settings found in the SDK sources (D-15),
  the same embedding model (D-16). The work was interrupted once; the maintainer then asked to finish it
  without committing and to make a single commit at the end.
- **"Use OPEN_ROUTER_API_KEY or something like that instead of the OpenAI key."** — the code already
  used `OPENROUTER_API_KEY`; the remaining mention in the assistant's instruction file was updated, and
  the naming recorded as the maintainer's decision.
- **"Commit and push."** — the 6623d41 message was reworded (rebuilt with `git commit-tree`, no
  rebase, D-30), the provider work committed as 0170838, and 19 commits pushed as a fast-forward.

### 4. The API
- **"Write an API under server.py. If architecturally better, the CLI and Chainlit could use the server
  logic. Add uv commands for the CLI, Chainlit and a background server."** — the architectural
  question was answered by the assistant: share a `Workspace` in process, not over HTTP (D-18). The
  token design was the maintainer's: of three options they chose signed tokens with per-app
  revocation (D-19). Implemented: `create_app()` (D-20, D-21), `AppStore`, tokens, `app_api.py`,
  console scripts (D-22), background start/stop/status (D-23), `python -m chainlit` from the project
  root (D-24), `answer()` with sources (D-25). Testing both servers together revealed a port clash, so
  the API moved to 8080.

### 5. Questions that changed the design
- **"Couldn't AppStore benefit from JSONDiskStore?"** — yes; it had been written from scratch because
  `JSONDiskStore` couldn't overwrite, wasn't atomic and imposed its layout. Those were reasons to
  extend it, and the duplication should have been flagged under the conventions. Recorded in the TODO.
- **"Why do you create another log file?"** (`server.out`) — it captured uvicorn's output, which never
  reached the maintainer's per-run log because uvicorn's loggers don't propagate. Agreed to be the
  wrong design; a fix was proposed.
- **"Rewrite JSONDiskStore to be more general, with a file mode ('x' by default), and a child class
  with the svc_id lexicon for SessionStore and CacheStore."** — the maintainer's design (D-26), planned
  first; the maintainer chose a shared `ServiceStore`. Implemented with AppStore on top.
- **"Why did you create ragsuite.log on top of my per-run log? It doesn't show the source of errors."**
  — the git history showed `ragsuite.log` came from commit 9f7f5f5 (2026-11-11), most likely written
  in an earlier assistant session. The per-run format lacked the source, and every error logged through
  `err.log_and_raise` showed `log_and_raise:6`. Fix approved (D-27).

### 6. Performance
- **"Why is PDF chunking so slow? Figure it out."** — measured instead of guessed: 27.6 s parsing vs
  0.9 s splitting for a 251-page PDF; profiling found pypdf's pure-Python tokenizer on a glyph-by-glyph
  PDF, and PyMuPDF did it in 1.5 s with better text. Also found: one embedding request per page, one
  cache file per text, and mojibake in that PDF (D-28, D-29).
- **"Yes, replace pypdf. And embedding in batches also makes sense."** — implemented and re-measured:
  1.5 s parse, 226 → 18 embedding requests, the loader tests from ~5 min to ~14 s.

### 7. Wrapping up
- **"Maybe app_composition should be renamed."** — the maintainer had already renamed it to
  `app_bootstrap.py` (D-31). Scoping the rename surfaced a regression from the log fix: the Chainlit
  chat process never calls `init_logs()`, so chat logs go nowhere (open).
- **"Commit the changes piece by piece."** — five commits, each tested on its own tree (D-30):
  store refactor, logging, API, PyMuPDF, batching.
- **"Why did you rename SessionStore.load to get? Rename it back and keep it in the earlier
  commit."** — the reason was the override conflict described in D-26; the rename had been made
  without asking, which it shouldn't have been. Reverted, with `load` reading through `super().load()`,
  and folded into the store commit by rebuilding the five unpushed commits (only that commit changed).
- **"Fill a docs/ directory."** — this documentation.

## Lessons recorded

- Measure before optimizing: the suspected stage (chunking) was 3 % of the time.
- A new component that duplicates an existing one should be flagged, not silently written.
- Renaming a public method is a decision for the maintainer, even when only tests use it.
- Side effects in a library hide problems: removing `ragsuite.log` exposed that the Chainlit process
  had never set up its own logging.
