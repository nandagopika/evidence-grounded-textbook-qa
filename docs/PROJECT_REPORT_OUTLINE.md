# Project report outline (suggested chapters)

Each chapter lists *what to write* and *which artefact in this repository supports it*. Replace every bracket with your own content/results. **Only report experimental numbers that you obtained from a real run on your real textbook and dataset.**

**Title page, certificate, declaration, acknowledgements, abstract (≤ 250 words), keywords** (RAG, hybrid retrieval, BM25, FAISS, multilingual embeddings, Telugu, hallucination, claim verification, Gemini).

## 1. Introduction
1.1 Motivation: students trust LLM answers; hallucinations; textbooks as authoritative sources. 1.2 Problem statement. 1.3 Objectives (map to RQ1–RQ4 in `docs/RESEARCH_METHODOLOGY.md`). 1.4 Scope and limitations (text PDFs, English/Telugu, one domain). 1.5 Contributions. 1.6 Report organisation.

## 2. Literature review
RAG (Lewis et al., 2020); dense retrieval & E5 (Wang et al., 2022/2024 *multilingual-e5*); BM25 (Robertson & Zaragoza); Reciprocal Rank Fusion (Cormack et al., 2009); hallucination in LLMs; attributed / citation-grounded QA; NLI-based fact verification and claim decomposition (e.g. FEVER-style, RAGAS, ALCE); abstention / unanswerable QA (SQuAD 2.0); Indian-language and cross-lingual retrieval. Finish with a **gap table** comparing related systems with yours. *(Verify every citation yourself before including it.)*

## 3. System requirements and analysis
Functional (the 22 requirements: see README feature table) and non-functional requirements (accuracy, latency, reliability, security, usability); use cases (student asks question, uploads book, evaluator compares systems); constraints (API quotas, hosting RAM). *Artefacts:* README, `.env.example`.

## 4. System design
4.1 Architecture (`docs/ARCHITECTURE.md` diagrams). 4.2 Module design. 4.3 Data design (chunk, index files, evaluation dataset format). 4.4 Algorithms: chunking, BM25 formula, RRF formula, sufficiency scoring, claim verification (pseudo-code). 4.5 Prompt design (`generation/prompts.py`). 4.6 Telugu handling (verify-then-translate). 4.7 UI design (screenshots, see `docs/SCREENSHOTS.md`). 4.8 Design decisions and alternatives considered.

## 5. Implementation
Technology stack and versions (`docs/TESTING_REPORT.md`, `requirements.txt`); key code walkthroughs (PDF extraction & page labels, hybrid retrieval, verification); error handling, caching, retries, logging; deployment (`docs/DEPLOYMENT.md`).

## 6. Testing
Test strategy and levels; the test matrix and results from `docs/TESTING_REPORT.md` (184 offline tests; what was *not* tested); bugs found and fixed; limitations of testing.

## 7. Experimental evaluation
7.1 Setup: textbook, dataset construction and annotation, models and versions, hardware. 7.2 Metrics (`RESEARCH_METHODOLOGY.md` §4). 7.3 Results: retrieval comparison; end-to-end four-system comparison; abstention; English vs Telugu; latency. 7.4 Ablations. 7.5 Error analysis (use `per_question.csv`: look at failures, categorise). 7.6 Human validation of the automatic metrics. 7.7 Threats to validity.
*(Everything under 7.3–7.6 must come from a real run. The bundled smoke test is for software testing only.)*

## 8. Discussion
What worked, what did not, why (link to error analysis); practical lessons (page-label offsets, TOC pollution, ZWNJ in Telugu); ethical considerations (copyright, over-reliance, bias, privacy).

## 9. Conclusion and future work
Summary against objectives; future work: OCR, tables/figures, re-ranking with cross-encoders, fine-tuned verifier (NLI model), larger multilingual evaluation, user study, answer generation in Telugu with direct verification, conversation memory.

## References · Appendices
A. Prompt texts · B. Dataset format and annotation guidelines · C. Full result tables · D. Screenshots · E. Installation/deployment commands · F. Source-code listing of key modules · G. Viva questions (`docs/VIVA_QA.md`).

## Suggested paper structure (6–8 pages)
Abstract · Introduction · Related work · Method (hybrid retrieval, sufficiency, claim verification, Telugu pipeline) · Experimental setup · Results & analysis · Limitations · Conclusion. Lead with RQ3 (verification + abstention) as the main contribution and RQ1/RQ4 as supporting results.
