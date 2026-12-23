# Architecture

## 1. Layers and modules

| Layer | Package / module | Responsibility |
|---|---|---|
| UI | `app/` | Streamlit pages: Ask, Documents, Retrieval comparison, Evaluation, Status. Contains no business logic. |
| Wiring | `app_context.py`, `pipelines/factory.py` | Build settings, embedder, document manager, pipelines |
| Ingestion | `ingestion/pdf_extractor.py`, `chunker.py` | PDF → page-tagged blocks → chunks with exact page metadata |
| Indexing | `indexing/` | embeddings (E5 + offline test embedder), FAISS store, BM25, index persistence |
| Language | `language/` | script-based detection, Telugu→English glossary, Gemini translation |
| Retrieval | `retrieval/` | query processing, dense / sparse / hybrid retrieval, RRF |
| Generation | `generation/` | LLM client (Gemini), prompts, generators |
| Verification | `verification/` | evidence sufficiency, claim verifiers, citation validation |
| Orchestration | `pipelines/qa_pipeline.py` | the four systems behind one `answer()` call |
| Documents | `documents/manager.py` | upload validation, indexing, registry |
| Evaluation | `evaluation/` | datasets, metrics, runner, calibration, reports |
| Cross-cutting | `config.py`, `cache.py`, `retry.py`, `logging_utils.py`, `textutils.py`, `models.py` | settings, caches, backoff, key-redacting logs, Telugu-safe text utilities, data classes |

Dependencies point downwards only (UI → pipelines → retrieval/generation/verification → indexing → ingestion). The LLM is accessed through a 1-method protocol (`LLMClient.generate`), so Gemini can be replaced or faked in tests.

## 2. Indexing flow
```mermaid
flowchart TD
  U[PDF bytes] --> V[validate: %PDF header, size, password, page limit]
  V --> X[PyMuPDF dict extraction per page]
  X --> M[margin analysis: repeated headers/footers and page numbers removed]
  X --> H[heading detection from font size / bold]
  X --> L[page labels: embedded PDF labels, else constant footer offset]
  M & H & L --> C[chunker]
  C -->|"max 180 words, overlap 30, break at level 1-2 headings, TOC dot-leader lines dropped"| K[chunks with per-sentence pages]
  K --> E[E5 'passage: ' embeddings] --> F[(faiss.index  IndexFlatIP)]
  K --> J[(chunks.jsonl)]
  K --> B[BM25 built at load time]
```
Stored per document in `data/indexes/<doc_id>/` (`meta.json`, `chunks.jsonl`, `faiss.index`); `doc_id` = first 12 hex chars of the PDF's SHA-256. The index records the embedder name; loading with a different embedder raises `IndexMismatchError`.

**Why these choices**
* *Exact page metadata:* each sentence keeps its own PDF page, so a chunk spanning pages 5–6 still cites the right page for each piece of evidence. The citation shows the **printed** page and the **PDF** page when they differ (front matter makes them differ in almost every textbook).
* *Heading policy:* only level 1–2 headings force a chunk boundary; minor headings stay inline (they help lexical matching: “IaaS” appears in the chunk even if the body says “it”). Flagged `is_heading` so they are never used as evidence.
* *`IndexFlatIP` on normalised vectors* = exact cosine search; thousands of chunks do not need approximate search.
* *Own BM25* (≈ 60 lines): inspectable (`explain()` powers the dashboard), no extra dependency, unit-tested against hand calculation.

## 3. Question-answering flow (system 4, the proposed system)
```mermaid
sequenceDiagram
  participant U as User
  participant QP as QueryProcessor
  participant R as Retriever
  participant S as SufficiencyChecker
  participant G as Generator (Gemini)
  participant V as ClaimVerifier
  U->>QP: question (en/te)
  QP-->>R: dense_text (original) + sparse_text (English terms)
  R->>R: FAISS top-30 + BM25 top-30 → RRF → top-5
  R->>S: passages
  alt coverage / similarity / LLM judge says insufficient
    S-->>U: refusal + reason + signals
  else sufficient
    S->>G: passages (P1..P5) + question
    G-->>V: JSON sentences with passage ids
    V->>V: Supported / Partial / Unsupported per claim
    V-->>U: answer without unsupported claims + page citations + verdict table (or refusal if nothing verifies)
  end
```

### 3.1 Retrieval
* Dense: `"query: " + question` embedded by multilingual-e5 → cosine top-`candidate_k` (30).
* Sparse: BM25 over stemmed content terms (stopwords and generic question words removed).
* **RRF:** `score(d) = Σ_r w_r / (60 + rank_r(d))` – no score normalisation needed; documents found by both rankers rise to the top.

### 3.2 Telugu
1. `detect_language`: Telugu if ≥ 25 % of letters are in the Telugu block (so “IaaS, PaaS మరియు SaaS మధ్య తేడా ఏమిటి?” counts as Telugu); other scripts are refused politely.
2. **Dense retrieval uses the original Telugu** (light normalisation only – zero-width joiners are preserved because they are part of correct orthography). multilingual-e5 places Telugu and English in one space.
3. **BM25 uses an English translation** (+ any Latin tokens): Gemini (cached) → else the offline glossary (flagged *degraded*).
4. Generation and verification happen **in English** (evidence is English; lexical/LLM verification is reliable there). The verified answer is then **translated to Telugu** by Gemini with `[p. N]` markers preserved (**verify-then-translate**). Without Gemini the English verified answer is shown with a note. Trade-off: the translation step itself is not verified – disclosed in the UI.

### 3.3 Evidence sufficiency (refusal)
Cheapest first: (1) IDF-weighted **query-term coverage** in the retrieved passages ≥ `MIN_QUERY_COVERAGE` (0.5) – out-of-domain terms such as “qubit” are rare in the corpus, hence carry high IDF, hence drag coverage down; (2) optional **dense-similarity floor** (disabled until calibrated); (3) optional **Gemini judge** that asks whether the passages *state* the answer (catches same-vocabulary-but-not-answered questions). After generation: the generator may itself set `answerable=false`; and verification can withhold the answer when no claim is fully supported or fewer than half of the claims are at least partially supported.

### 3.4 Claim verification
* Claim = one answer sentence.
* **Lexical verifier (offline):** best evidence window (sentence or two adjacent sentences) by IDF-weighted term overlap. ≥ 0.75 → Supported; ≥ 0.40 → Partially Supported; else Unsupported. Guards: a **number** in the claim missing from the evidence, or a **negation mismatch**, caps the verdict at Partially Supported.
* **LLM verifier (Gemini):** NLI-style verdict with a *verbatim quote*. The quote is validated against the passage text (≥ 85 % token overlap); an unverifiable quote or almost no lexical overlap (< 0.2) downgrades the verdict one level – the verifier cannot simply “agree”. Claims the LLM skipped, or an LLM failure, fall back to the lexical verifier.
* Output includes the evidence sentence, its **exact page**, and whether the passage the generator *cited* really supports the claim (`cited_ok`).

## 4. The four systems in code
`QAPipeline.answer(question, mode)`: `NO_RAG` (LLM only), `SEMANTIC_RAG` (dense retrieval + grounded generation), `HYBRID_RAG` (RRF + grounded generation), `HYBRID_VERIFIED` (adds sufficiency check + verification + filtering). Systems 2–3 may still refuse if the generator reports `answerable=false` – that is part of those systems.

**Graceful degradation:** no key → extractive generator; Gemini error during generation → extractive fallback + note; verifier error → lexical verifier; translation error → glossary / English answer; model name retired → next model in `GEMINI_MODEL`.

## 5. Reliability features
| Concern | Mechanism |
|---|---|
| Transient API failures | `retry_call`: exponential backoff (1 s, 2 s, 4 s … cap 20 s) + jitter, on 408/409/425/429/5xx and network errors; auth/4xx errors fail fast |
| Model renamed/retired | `GEMINI_MODEL` fallback chain on 404 / “model not found” |
| Rate limits | optional `GEMINI_MIN_INTERVAL_SECONDS` throttle |
| Cost / speed | on-disk JSON cache for LLM and translation responses (key = hash of model+prompt+flags); in-memory LRU for query embeddings; Streamlit `cache_resource` for models/pipelines |
| Bad uploads | friendly errors: empty, not a PDF, corrupt, password-protected, scanned (no text), too large/many pages |
| One bad evaluation question | recorded in the `error` column; run continues |
| Logging | `logs/app.log` (rotating, 1 MB × 3) + console; a filter redacts API keys/tokens/Bearer strings |
| Secrets | only from environment/secrets store; `.env` git-ignored; nothing is hard-coded |

## 6. Security notes / threat model
* **Prompt injection through the PDF:** passage text is untrusted input placed in the prompt. The system prompt instructs the model to treat passages as data, JSON output is parsed and validated, invented passage ids are dropped, and verification re-checks every claim against the passages. This reduces but cannot eliminate the risk.
* **Uploads** are validated (`%PDF` header, size/page limits) and parsed by PyMuPDF; keep dependencies updated.
* **No authentication** is built in – use the hosting platform's access control for private deployments.

## 7. Extending
* Another LLM: implement `LLMClient.generate` (see `ScriptedLLM` for the shape).
* A cross-encoder re-ranker: add after `Retriever._hybrid`.
* OCR for scanned PDFs: add before chunking in `extract_pdf` (e.g. render pages and OCR), keeping the same `PageData` structure.
* Another language: add detection, a glossary and a translation prompt; dense retrieval already works for any language E5 supports.
