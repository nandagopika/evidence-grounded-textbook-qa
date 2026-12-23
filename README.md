# Evidence-Grounded Textbook Question Answering

**Retrieval-Augmented Generation (RAG) + Large Language Models for English and Telugu questions over a textbook PDF, with page-level citations, claim-level verification, and refusal when the book does not contain the answer.**

Final-year B.Tech CSE project (2027 batch) · Python 3.12 · Streamlit · PyMuPDF · multilingual-e5-base · FAISS · BM25 · Reciprocal Rank Fusion · Gemini (Google GenAI SDK)

> **Honest status.** Everything that can run without internet is implemented and tested (**184 tests pass, 0 fail**, see [docs/TESTING_REPORT.md](docs/TESTING_REPORT.md)). Three things could **not** be exercised in the environment where the code was written and are covered by ready-made opt-in tests you run on your own machine: the real `multilingual-e5-base` model, live Gemini API calls, and actual hosting deployments. Numbers in `docs/sample_results/` come from a **synthetic smoke test and are not research results.**

---

## What it does

1. Upload a **text-based PDF** textbook (or use the bundled synthetic sample).
2. Ask a question in **English or తెలుగు**.
3. The system retrieves evidence with **hybrid search** (dense multilingual-e5 + BM25, fused by Reciprocal Rank Fusion).
4. It decides whether the evidence is **sufficient**; if not, it **refuses** and tells you why.
5. Otherwise Gemini writes a short answer using **only the retrieved passages**, citing passage ids.
6. Every sentence is **verified claim by claim** (*Supported / Partially Supported / Unsupported*); unsupported claims are removed.
7. You get the answer with **page-level citations** (printed page *and* PDF page), the verdict table, and the supporting evidence.

| Feature | Where |
|---|---|
| PDF extraction, page metadata, header/footer removal, printed-page labels | `src/textbookqa/ingestion/pdf_extractor.py` |
| Section- and sentence-aware chunking | `ingestion/chunker.py` |
| multilingual-e5-base embeddings (+ offline test embedder) | `indexing/embeddings.py` |
| FAISS vector search · BM25 (own implementation) | `indexing/vector_store.py`, `indexing/bm25.py` |
| Hybrid retrieval with RRF | `retrieval/fusion.py`, `retrieval/retriever.py` |
| Gemini client (retries, model fallback, cache, key redaction) | `generation/llm.py` |
| Grounded generation, no-RAG baseline, offline extractive fallback | `generation/generators.py` |
| Insufficient-evidence detection | `verification/sufficiency.py` |
| Claim-level verification, citation validation | `verification/verifier.py`, `verification/citations.py` |
| English + Telugu (detection, glossary, Gemini translation, routing) | `language/`, `retrieval/query_processor.py` |
| The four compared systems | `pipelines/qa_pipeline.py` |
| Metrics, datasets, runner, reports, threshold calibration | `evaluation/` |
| Streamlit UI (Ask · Documents · Retrieval comparison · Evaluation · Status) | `app/` |

## The four systems that are compared

| # | System | What it shows |
|---|---|---|
| 1 | Gemini **without** RAG | what the LLM "knows" without the book (needs a Gemini key) |
| 2 | **Basic semantic RAG** | dense FAISS retrieval → grounded generation |
| 3 | **Hybrid RAG** | BM25 + FAISS fused with RRF → grounded generation |
| 4 | **Hybrid RAG + claim verification** (proposed) | 3 + sufficiency check + claim verification + abstention |

## Quick start (about 10 minutes)

```bash
# 1. Install Python 3.12 from python.org, then in the project folder:
python -m venv .venv
# Windows: .venv\Scripts\activate        macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt           # first install downloads PyTorch (CPU) - be patient

# 2. Check everything is installed
python scripts/check_environment.py

# 3. (Optional but recommended) add your Gemini key
cp .env.example .env                      # Windows: copy .env.example .env   - then edit .env

# 4. Run the app
streamlit run app/streamlit_app.py
```

In the app click **“Load the sample textbook”**, then try *“What is a hypervisor?”* or *“లోడ్ బ్యాలెన్సింగ్ ఎలా పనిచేస్తుంది?”*.
Full beginner instructions: **[docs/INSTALLATION.md](docs/INSTALLATION.md)**.

**No Gemini key?** The app still works in *offline mode*: answers are extracted sentences from the book (always grounded), Telugu questions work for glossary terms, and the “Gemini without RAG” system is unavailable. **No internet for the embedding model?** With `EMBEDDING_BACKEND=auto` the app falls back to a deterministic *test* embedder and says so loudly in the sidebar; use `EMBEDDING_BACKEND=e5` for real work.

### Command-line tools

```bash
python scripts/ask.py --sample "How much downtime per year does 99.99 percent availability allow?"
python scripts/build_index.py path/to/textbook.pdf
python scripts/run_evaluation.py --sample                                   # synthetic smoke test
python scripts/run_evaluation.py --pdf book.pdf --dataset my_eval.json      # your real evaluation
python scripts/calibrate_thresholds.py --pdf book.pdf --dataset dev.json    # tune abstention thresholds
python scripts/generate_sample_assets.py                                    # regenerate sample PDF/dataset
pytest                                                                      # offline test-suite (about a minute)
```

## Architecture at a glance

```mermaid
flowchart LR
  PDF[PDF upload] --> EX[PyMuPDF extraction<br/>pages, headings, labels] --> CH[Chunking<br/>section + sentence aware] --> EMB[multilingual-e5<br/>passage embeddings]
  EMB --> FA[(FAISS)]
  CH --> BM[(BM25)]
  Q[English / Telugu question] --> QP[Language detection<br/>+ translation for BM25]
  QP --> DR[Dense retrieval<br/>original text] --> FA
  QP --> SR[Keyword retrieval<br/>English terms] --> BM
  FA --> RRF[Reciprocal Rank Fusion]
  BM --> RRF
  RRF --> SUF{Evidence<br/>sufficient?}
  SUF -- no --> REF[Refuse with reason]
  SUF -- yes --> GEN[Gemini: grounded answer<br/>with passage ids]
  GEN --> VER[Claim-level verification]
  VER --> OUT[Answer + page citations<br/>+ verdict table]
```
Details: **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.

## Evaluation (and what is and is not claimed)

The framework computes **Precision@K, Recall@K, MRR, retrieval latency, answer correctness (key-point recall + token F1), faithfulness, citation validity/precision/support, unsupported-claim rate, and abstention precision/recall/F1**, for all four systems, in English and Telugu (95 % bootstrap CI for correctness, plus a paired-bootstrap helper for comparing systems). See **[docs/RESEARCH_METHODOLOGY.md](docs/RESEARCH_METHODOLOGY.md)**.

* `data/sample/` contains a **synthetic** 20-page textbook and a **synthetic** 52-question dataset (39 answerable incl. 8 Telugu, 13 unanswerable incl. deliberately hard “same-vocabulary” cases).
* Running it offline gives a **smoke test** (`docs/sample_results/synthetic_smoke_test/`). Every report and chart is stamped *“SYNTHETIC SMOKE TEST – NOT RESEARCH RESULTS”*. For example, offline all systems have faithfulness 1.0 simply because the extractive generator copies sentences – a meaningless number for research.
* **Real research results require:** a real textbook, a properly annotated dataset (guide in the methodology doc), real `multilingual-e5-base`, and a Gemini key. Then run `scripts/run_evaluation.py`; the report is labelled `user_dataset` instead.

![Smoke-test retrieval chart](docs/images/smoke_test_retrieval.png)

## Screenshots

The build environment had no browser, so **no UI screenshots are included** (and none were faked). Follow [docs/SCREENSHOTS.md](docs/SCREENSHOTS.md) (≈ 5 minutes) to capture them and add them here.

## Project layout

```
app/                    Streamlit UI (streamlit_app.py + pages/)
src/textbookqa/         the library (ingestion, indexing, retrieval, generation, verification,
                        language, pipelines, documents, evaluation, sample_data)
scripts/                command-line tools
tests/                  unit/, integration/, live/ (opt-in; needs Gemini key / e5 model)
data/sample/            synthetic textbook PDF + synthetic evaluation dataset
docs/                   installation, deployment, architecture, methodology, report outline, viva Q&A, testing report
deploy/vercel-landing/  optional static landing page for Vercel
Dockerfile, render.yaml, .github/workflows/tests.yml, .env.example, requirements*.txt
```

## Configuration

All settings are environment variables (see `.env.example`). The important ones: `GEMINI_API_KEY`, `GEMINI_MODEL` (comma-separated fallback chain – model names change often, check Google’s model list), `EMBEDDING_BACKEND` (`auto|e5|offline`), `EMBEDDING_MODEL`, `TOP_K`, `RRF_K`, `MIN_QUERY_COVERAGE`, `MIN_DENSE_SIMILARITY`. **Secrets are never stored in the repository**; `.env` is git-ignored.

## Deployment

Short answer: **Vercel cannot host the Python RAG backend** (stateless functions, bundle-size limits, no long-lived Streamlit server). Use Streamlit Community Cloud (free demo) or a Docker host such as Render, and optionally a static Vercel landing page. Evaluation of options and step-by-step instructions: **[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)**. GitHub upload: **[docs/GITHUB_UPLOAD.md](docs/GITHUB_UPLOAD.md)**.

## Known limitations (read before demoing)

* PDFs need a text layer – **no OCR** for scanned books. Tables/figures are not interpreted.
* Telugu *answers* need Gemini (they are translations of the verified English answer; the translation itself is not verified).
* The offline glossary covers cloud-computing vocabulary only; unknown Telugu words rely on dense retrieval.
* The lexical verifier is conservative about paraphrase; with Gemini the LLM verifier is used (its quotes are validated against the passages).
* Abstention thresholds are uncalibrated defaults – calibrate on your data.
* Questions that reuse the book’s vocabulary but ask for facts it lacks (e.g. “current share price of Amazon”) are only caught by the optional Gemini sufficiency judge (two tests document this as expected-fail offline).
* No authentication or rate limiting: do **not** put your personal API key on a public deployment.

## Licence

MIT (see `LICENSE`; replace the copyright holder with your name). The sample textbook is synthetic text written for this project. **Do not commit a copyrighted textbook PDF to a public repository.**
