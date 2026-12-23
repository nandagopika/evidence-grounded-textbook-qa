# Testing report

*Generated from the actual test run (JUnit XML) and the saved evaluation outputs – nothing below was typed by hand.*

## 1. Verdict

| | |
|---|---|
| **Passed** | **184** |
| **Failed** | **0** |
| Expected failures (`xfail`, documented known limitations) | 2 |
| Skipped (opt-in **live** tests that need a Gemini key / the real e5 model) | 2 |
| Wall-clock time | 52 s |

Command: `python -m pytest` (offline; default `-m "not live"`). **“Fully tested” is NOT claimed:** the live Gemini and real multilingual-e5 paths, Docker, hosting platforms and GitHub Actions were never executed – see §6.

## 2. Environment
- Python 3.12.3 on Linux (sandbox, no internet except PyPI; Hugging Face and the Gemini API were unreachable)
- `streamlit==1.68.0`
- `pymupdf==2.3`
- `faiss-cpu==1.16.1`
- `numpy==2.5.4`
- `pandas==3.0.6`
- `scikit-learn==1.9.1`
- `matplotlib==3.11.2`
- `google-genai==3.12.0`
- `python-dotenv==1.2.4`
- `pytest==9.2.0`
- `sentence-transformers` and `torch` were **not installed** (CUDA wheels exceeded the sandbox disk; the model could not be downloaded anyway).

## 3. Results per test file
| test file | passed | failed | xfailed | covers |
|---|---|---|---|---|
| `tests/live/*` (2 modules) | skipped | – | – | opt-in tests needing a Gemini key / the real e5 model; **never executed by the author** |
| `tests/integration/test_cli_and_app.py` | 10 | 0 | 0 | CLI scripts, **Streamlit pages via AppTest (English, Telugu, refusal, dashboards)**, **real Streamlit server start + health check** |
| `tests/integration/test_documents_evaluation.py` | 14 | 0 | 0 | document manager, index persistence/mismatch, evaluation runner, report files, per-question error isolation, run classification, calibration |
| `tests/integration/test_gemini_flow_fake_llm.py` | 12 | 0 | 0 | full pipeline in Gemini mode with scripted LLM: hallucination removed, invented citation flagged, forged quote rejected, judge veto, fallbacks, verify-then-translate, no-RAG baseline |
| `tests/integration/test_pipeline_english_telugu.py` | 40 | 0 | 2 | **English** questions across 3 systems with page-citation checks, **Telugu** retrieval/routing/mixed-script, **unanswerable** refusals, known-limitation xfails, false-refusal guard |
| `tests/unit/test_bm25_fusion_store.py` | 8 | 0 | 0 | BM25 vs hand calculation, **RRF hybrid ranking** vs formula/weights/ties/duplicates, FAISS search/save/load/edge cases |
| `tests/unit/test_chunking.py` | 9 | 0 | 0 | chunk size limits, exact per-sentence page metadata, multi-page chunks, no chapter mixing, overlap, TOC exclusion, hard split |
| `tests/unit/test_embeddings_language.py` | 14 | 0 | 0 | offline embedder, **E5 wrapper prefixes/normalisation via stub model**, embedder factory fallback, language detection, Telugu glossary, translator |
| `tests/unit/test_generators_verifier.py` | 16 | 0 | 0 | grounded/no-RAG/extractive generators, **claim verification (lexical + LLM with quote validation)**, sufficiency signals, **citation validation** |
| `tests/unit/test_infrastructure.py` | 9 | 0 | 0 | retry/backoff, LRU + disk cache, secret redaction, settings parsing, no-secrets checks |
| `tests/unit/test_llm_client.py` | 14 | 0 | 0 | Gemini client against a fake SDK client **and the real SDK config types**: retries, model fallback, empty response, cache, throttle, key never leaks, JSON parsing/repair |
| `tests/unit/test_metrics_dataset.py` | 17 | 0 | 0 | P@K, R@K, MRR, abstention P/R/F1 (vs scikit-learn), key-point recall, bootstrap, paired bootstrap, dataset loading/validation, sample-annotation consistency |
| `tests/unit/test_pdf_extraction.py` | 13 | 0 | 0 | page-wise extraction with accurate page metadata, header/footer removal, printed page labels, headings, hyphenation, corrupt / empty / encrypted / scanned PDFs, size & page limits |
| `tests/unit/test_textutils.py` | 8 | 0 | 0 | Telugu-safe tokenizer, stemmer (incl. IaaS/PaaS/SaaS), sentence splitter, numbers, negation |

### How this maps to the requested checks
| Requested check | Where / how it was verified |
|---|---|
| Dependency and import checks | `scripts/check_environment.py` (also run inside the test-suite) + every test imports the package |
| Unit tests | `tests/unit/` |
| Integration tests | `tests/integration/` |
| PDF extraction | `test_pdf_extraction.py` (+ real sample PDF with front matter, footers, headings, page labels) |
| Chunking | `test_chunking.py` |
| Retrieval | `test_pipeline_english_telugu.py` (gold page found for ≥ 37 of 39 sample questions, regression guard), `test_bm25_fusion_store.py` |
| Hybrid ranking (RRF) | `test_bm25_fusion_store.py` (formula, weights, ties, duplicates) + retrieval-comparison dashboard test |
| Citation validation | `test_generators_verifier.py`, `test_gemini_flow_fake_llm.py` (invented passage id P77 detected) |
| Claim verification | `test_generators_verifier.py`, `test_gemini_flow_fake_llm.py` |
| English / Telugu queries | `test_pipeline_english_telugu.py`, app tests |
| Unanswerable questions | `test_pipeline_english_telugu.py` (8 refusals + 2 documented xfails + false-refusal guard) |
| Streamlit startup | `test_cli_and_app.py`: AppTest on all 5 pages **and** a real `streamlit run` with `/_stcore/health` = `ok` |
| Mutation sanity check | RRF formula was deliberately broken once: 2 tests failed, restored: all passed |

## 4. Smoke-test evaluation (synthetic) – **NOT research results**
> Synthetic 20-page book, synthetic 52 questions (39 answerable, 13 unanswerable; 8 + 3 Telugu), offline *test-only* embedder, **no Gemini** (extractive generator; system 1 skipped). These tables only show that the evaluation machinery runs and produces sensible, internally consistent numbers.

**Answer quality and abstention**

| system | n_questions | correctness | faithfulness | unsupported_claim_rate | citation_precision | abstention_precision | abstention_recall | abstention_f1 | false_abstention_rate |
|---|---|---|---|---|---|---|---|---|---|
| 2. Semantic RAG | 52 | 0.692 | 1.000 | 0.000 | 0.876 | 1.000 | 1.000 | 1.000 | 0.000 |
| 3. Hybrid RAG | 52 | 0.705 | 1.000 | 0.000 | 0.863 | 1.000 | 0.846 | 0.917 | 0.000 |
| 4. Hybrid + verification | 52 | 0.705 | 1.000 | 0.000 | 0.850 | 1.000 | 0.846 | 0.917 | 0.000 |

**Retrieval (answerable questions with gold pages)**

| method | n | p@1 | p@5 | r@1 | r@3 | r@5 | mrr | latency_mean_ms |
|---|---|---|---|---|---|---|---|---|
| dense | 39 | 0.821 | 0.333 | 0.795 | 1.000 | 1.000 | 0.910 | 0.327 |
| sparse | 39 | 0.974 | 0.344 | 0.949 | 1.000 | 1.000 | 0.987 | 0.167 |
| hybrid | 39 | 0.974 | 0.344 | 0.949 | 1.000 | 1.000 | 0.987 | 0.727 |

**Honest reading of the smoke test**
* Faithfulness 1.0 and unsupported-claim rate 0.0 are **trivial**: the extractive generator copies sentences from the book. They say nothing about verification quality – that needs real Gemini output (the scripted-LLM integration tests exercise that logic instead).
* Systems 2-4 look alike because the generator refuses on its own when no sentence covers the question; the added value of the sufficiency check/verification can only be measured with Gemini.
* Semantic RAG has the best abstention here only because the stand-in embedder retrieves worse passages and the generator then refuses – an artefact, which is exactly why smoke-test numbers must never be cited.
* Hybrid system, unanswerable questions answered (should have abstained): **u03, tu03** (same-vocabulary cases: every word occurs in the book). Answerable questions wrongly refused: **none**. Answerable questions with correctness < 0.5: **q03, q05, q07, q08, q13, q15, q16, q29, t02, t08** (extractive answers return the best sentence, not full lists).
* Retrieval is near-perfect because the book has only 30 chunks and the questions share vocabulary with it.

Charts: `docs/images/smoke_test_*.png`; full report: `docs/sample_results/synthetic_smoke_test/report.md`.

## 5. Defects found and fixed during testing
| # | Found by | Defect | Fix |
|---|---|---|---|
| 1 | Inspecting chunker output | Splitting at every sub-heading gave tiny chunks (mean 59 words, none spanning pages) | Only level 1-2 headings force a boundary; minor headings stay inline (`is_heading`) |
| 2 | Inspecting answers | Table-of-contents lines were retrieved/used as evidence | Dot-leader TOC lines excluded from chunking |
| 3 | Inspecting answers | Minor headings could be selected as answer sentences / evidence | `Sentence.is_heading` ignored by generators and verifier |
| 4 | Extraction inspection | Roman-numeral footer on page 2 not removed | Roman numerals normalised in repeated-footer detection |
| 5 | Unit test | Stemmer turned IaaS/PaaS/SaaS into iaa/paa/saa | Acronyms ending in “aas” left intact |
| 6 | Integration test | Query processor stripped zero-width joiners (correct Telugu orthography) before dense embedding | `light_normalize` for the dense side; aggressive normalisation only for lexical side |
| 7 | Code review of own tests | Vacuous assertions (`x == x or True`), a leftover `if False` branch, a live-test fixture not declared | Replaced by real assertions / fixed |
| 8 | Secret-scanner review | Fake keys in redaction tests matched Google key patterns (could block `git push`) | Built at runtime; repository scan is clean |
| 9 | Test run | Three test expectations were too strict for the *offline* extractive generator (list answers, source of a refusal, overlap count) | Expectations corrected and the limitation documented |

## 6. NOT tested (be explicit in your viva / report)
| Area | Status |
|---|---|
| Real `multilingual-e5-base` embeddings and retrieval quality | **Not run** (model unreachable). Wrapper logic verified with a stub; `tests/live/test_live_e5.py` is ready for you |
| Live Gemini calls (generation, JSON mode behaviour, Telugu translation quality, current model names/quotas) | **Not run**. Client verified against a fake SDK client and the installed SDK's real config types; `tests/live/test_live_gemini.py` is ready for you |
| Docker image build; Render, Streamlit Community Cloud, Vercel deployments; GitHub Actions workflow | **Not executed** |
| UI in a real browser (layout, Telugu font rendering) | **Not viewed** – only headless AppTest and a server health check |
| Scanned PDFs / OCR; very large books; multi-column layouts | Not covered (OCR not implemented; large-book performance unmeasured) |
| Windows / macOS | Tests ran on Linux only |
| Concurrency (multiple simultaneous users) | Not tested |

## 7. Known limitations demonstrated by tests
* `test_same_vocabulary_unanswerable_questions_known_limitation` (xfail ×2): “current share price of Amazon” and its Telugu version are answered offline because all their words occur in the book.
* Offline extractive answers return the single best-matching sentence(s): list-type questions (e.g. “six Rs”) are only fully answered with Gemini.

## 8. Reproduce
```bash
pip install -r requirements-dev.txt          # or the lightweight list in docs/INSTALLATION.md
python -m pytest                             # 184 passed expected
python scripts/run_evaluation.py --sample --out /tmp/smoke    # regenerates the smoke test
RUN_LIVE_TESTS=1 python -m pytest -m live    # real Gemini + real e5 (needs key and full install)
```
