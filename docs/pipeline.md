# The RAG pipeline

Two flows: **indexing** turns files into chunks in a vector index; **answering** turns a question into
retrieval queries, fuses what they retrieve and has the model answer from it.

```mermaid
flowchart LR
  subgraph Indexing
    F[files] --> R[FileSystemReader<br/>PyMuPDF / text]
    R --> S[SemanticTextSplitter]
    S -- sentence windows --> E[DocumentEmbedder]
    S --> C[(Chroma index)]
    C -- chunk texts --> E
  end
  subgraph Answering
    Q[question] --> H[HeuristicRouter]
    H --> T[translators<br/>identity, multi-query,<br/>decomposition, step-back, HyDE]
    T --> RQ[retrieve top-k<br/>per query]
    RQ --> C
    RQ --> F2[reciprocal rank fusion]
    F2 --> L[OpenAIClient]
    L --> A[Answer + sources]
  end
```

## 1. Reading files — `ingestion/FileSystemReader.py`

- Accepts explicit files and/or directories (sorted, breadth-first; `recursive=True` descends).
  Allowed formats default to `.txt` and `.pdf`; `.md` and `.html` can be enabled. A file named
  explicitly with a disallowed format raises; files found in a scanned directory are filtered silently.
- **PDF**: one `Document` per page, read with **PyMuPDF** (`page.get_text()`), with metadata
  `page` (0-based), `page_label` (the printed label such as `iii`; the page number when the PDF has
  none) and `total_pages`. Corrupted or password-protected PDFs raise `DocumentFormatError`.
  Why PyMuPDF and not pypdf: [D-28](decisions.md#d-28) (19× faster on real files, and pypdf put a space
  between every letter of some PDFs).
- **Text formats**: one `Document` per file.
- Every document gets `metadata["source"]` = the path. `Workspace.add_files` then replaces it with the
  name to cite (uploads are stored under neutral names).
- Optional `check_format=True` runs a per-format checker from `document_formats.py`.

## 2. Semantic splitting — `ingestion/SemanticTextSplitter.py`

Chunks follow topic shifts instead of a fixed size:

1. Split the text into sentences at `.`, `!` or `?` followed by whitespace.
2. For every sentence build a **window**: the sentence plus up to `SPLITTER.BUFFER_SIZE` (2) sentences
   on each side, so up to 5 sentences. Windows smooth out single short sentences.
3. Embed every window.
4. Compute the cosine distance between adjacent windows.
5. Split after sentence *i* wherever that distance is above the `SPLITTER.BREAKPOINT_PERCENTILE`
   (95th) percentile of all distances in the document: only the largest jumps become boundaries.
6. Each chunk is a `Document` inheriting the parent's metadata plus `chunk_index` and `parent_id`.

Details that matter:

- **Batching**: `split(docs)` first collects every document that needs splitting, then embeds the
  windows of *all* of them in one call, and slices the result back per document. A PDF is one
  document per page, so this replaced one request per page (226 for a 251-page PDF) with one call that
  `DocumentEmbedder` sends in batches (18 requests) ([D-29](decisions.md#d-29)). Output order equals input order.
- **Cache**: splits are cached per document under a key that hashes the document *and* the splitter
  configuration, so changing `BUFFER_SIZE` or the percentile misses the cache instead of returning
  stale splits ([D-07](decisions.md#d-07)). One-sentence documents are returned as they are.
- Every `split()` call is recorded as a session (see [storage.md](storage.md)).

## 3. Embedding — `embedding/DocumentEmbedder.py`

- **One embedder per process** (a thread-safe singleton): the splitter, the vector store and query
  embedding must use the same model, or distances between their vectors are meaningless ([D-05](decisions.md#d-05)).
- **Provider registry**: `EMBEDDER.PROVIDER` names an entry of `PROVIDERS`; a factory per provider
  builds the backend from `(model_name, base_url, api_key)`:
  - `huggingface` → `HuggingFaceEndpointEmbeddings` (HF's feature-extraction API; the provider's
    `BASE_URL`, the chat router, is not used for embeddings).
  - `openrouter` → `OpenAIEmbeddings` against `BASE_URL`, with `check_embedding_ctx_length=False`
    (send texts, not OpenAI token ids) and `encoding_format="float"` (the OpenAI SDK asks for base64
    otherwise) ([D-15](decisions.md#d-15)).
  - Tests register a `fake` provider with `DocumentEmbedder.register_provider`.
- **Deduplication and cache**: each distinct text is embedded once per call; document embeddings are
  cached on disk under `hash(provider, model, text)`. Query embeddings are not cached.
- **Batching**: texts still to embed are sent `EMBEDDER.BATCH_SIZE` (128) at a time, and each batch is
  cached as soon as it arrives, so a failure part-way keeps what was already embedded.

## 4. Indexing — `vectorstore/ChromaDocumentRetriever.py`

- Opens (or creates) a persistent Chroma index in the workspace's directory, using `DocumentEmbedder`
  as its embedding function.
- `add_docs(docs, do_split=True)` splits, then gives every chunk an id = SHA-256 of its content and
  metadata. Chroma **upserts** by id, so re-indexing the same file does not duplicate chunks
  ([D-06](decisions.md#d-06)); identical chunks within one batch are kept once.
- `retrieve(query, top_k)` is a plain similarity search.

## 5. Routing and query translation — `routing/`, `query_translation/`

`HeuristicAnalyzer` inspects the (normalized) question with cheap string rules:

| Signal | Rule |
|---|---|
| `has_logical_operators` | contains ` and `, ` or `, ` not ` |
| `is_comparative` | contains ` better `, ` worse `, ` more `, ` less `, ` than ` |
| `is_short` | at most `ROUTER.SHORT_QUERY_MAX_WORDS` (12) words |
| `is_ambiguous` | contains `maybe`, `possibly`, `could`, `might` |
| `is_question`, `is_how_to` | computed, not used for routing yet |

`HeuristicRouter.build_route()` turns them into a route (a method is never added twice):

| Always | If logical or comparative | If not short | If ambiguous |
|---|---|---|---|
| Identity (the question itself) | Decomposition | Multi-query | Step-back, then HyDE |

`run_route()` runs the translators in that order and merges their queries into one `QueryList`
(each translator's output is de-duplicated preserving order). LLM-backed translators use the prompts
from `config.json`:

- **Multi-query**: `ROUTER.QUANTITY` (4) rephrasings, one per line.
- **Decomposition**: 4 simpler sub-questions.
- **Step-back**: 4 more general questions.
- **HyDE**: one hypothetical passage (≤ `ROUTER.HYDE_MAX_TOKENS`) used *as a whole* as a query —
  splitting it into lines would destroy it ([D-09](decisions.md#d-09)).

The route and queries are recorded as a session.

## 6. Retrieval and fusion — `engine/RAGEngine.py`

`RAGEngine.answer(question)`:

1. Route and translate the question (step 5).
2. Retrieve `RETRIEVAL.TOP_K` (4) chunks for **each** query.
3. **Reciprocal rank fusion**: each chunk scores Σ 1 / (`RETRIEVAL.RRF_K` + rank) over the rankings it
   appears in (k = 60); chunks are identified by their id or, failing that, a content hash
   ([D-08](decisions.md#d-08)). The best `RETRIEVAL.RRF_TOP_K` (5) are kept; ties keep first-seen order.
4. Generate (step 7) and return `Answer(text, sources)`, where `sources` are the fused chunks.

RRF rewards chunks that rank well for several phrasings of the question without needing comparable
similarity scores across queries.

## 7. Generation — `llm/OpenAIClient.py`

- A LangChain `ChatOpenAI` against the provider's `BASE_URL` with the key from the provider's
  `API_KEY_ENV` ([D-14](decisions.md#d-14)); `LLM.MODEL_NAME` selects the model.
- The context is rendered as plain text, one block per chunk, headed by file name and page
  ([D-10](decisions.md#d-10)):

  ```
  [1] report.pdf, p.3
  …chunk text…

  [2] notes.txt
  …
  ```

- The system prompt (`PROMPT_TEMPLATES.SYSTEM`) tells the model to answer strictly from the context,
  to say "I don't know based on the provided document." otherwise, to report disagreements between
  pages, to quote numbers and names exactly and to cite pages (`p.X`).
- Every generation (query, context, response) is recorded as a session.

## Front-end specifics

- **Terminal**: prints the answer with `**bold**`/`*italic*` rendered as ANSI styles.
- **Chainlit**: indexing and answering run in worker threads so the event loop stays responsive.
- **API**: `/search` returns chunks without calling the LLM; `/ask` returns the answer and its sources.
