# Research methodology

> **What has actually been run:** only a *synthetic smoke test* (synthetic book, synthetic questions, offline test embedder, no LLM). **No research experiment has been performed.** This document describes how to run one properly with the tools in this repository. Never report smoke-test numbers as findings.

## 1. Research questions and hypotheses
* **RQ1** – Does hybrid retrieval (BM25 + dense, fused by RRF) retrieve the evidence page more reliably than dense-only retrieval for textbook questions? *H1: hybrid ≥ dense on Recall@K and MRR, especially for terminology-heavy and numeric questions.*
* **RQ2** – Does grounding in retrieved passages improve factual correctness and citation quality over an ungrounded LLM? *H2: systems 2–4 > system 1 on correctness against the book and on citation precision (system 1 has no citations).*
* **RQ3** – Does claim-level verification reduce unsupported claims and improve refusal on unanswerable questions without large loss of answer coverage? *H3: system 4 < system 3 on unsupported-claim rate; higher abstention F1; small increase in false abstention.*
* **RQ4** – Does multilingual dense retrieval support Telugu questions over an English textbook? *H4: Telugu Recall@K is lower than English but close; the gap is largest for questions whose terms are untranslated.*

## 2. Systems
| ID | System | Retrieval | Generation | Safeguards |
|---|---|---|---|---|
| S1 | Gemini without RAG | none | Gemini (own knowledge) | none |
| S2 | Basic semantic RAG | FAISS dense | Gemini grounded | generator may set `answerable=false` |
| S3 | Hybrid RAG | BM25 + FAISS, RRF (k=60) | Gemini grounded | same as S2 |
| S4 | Hybrid + verification | as S3 | as S3 | sufficiency check, claim verification, unsupported claims removed, abstention |

Controlled variables: same book, same index, same chunking, same top-k (5), same Gemini model and temperature 0, same prompts (`generation/prompts.py`, version recorded). Everything is saved in `summary.json` (`settings_snapshot`, `embedder_name`, `llm_name`, `generators`).

## 3. Data
### 3.1 Textbook
A text-based PDF of the Cloud Computing textbook, obtained legally. Record title, edition, ISBN and page count. Check extraction quality manually on ~20 random pages (headers removed? tables garbled? reading order?).

### 3.2 Evaluation dataset (the most important part)
Format: JSON or CSV (see `evaluation/dataset.py`; example `data/sample/eval_dataset_sample.json`). Fields: `id`, `question`, `language`, `answerable`, `reference_answer`, `key_points`, `gold_pages`, `category`, plus dataset-level `dataset_type: "real_annotated"`.

**Size (rule of thumb):** ≥ 100 answerable and ≥ 40 unanswerable questions, ≥ 30 in Telugu. With n = 100 a proportion near 0.8 has a 95 % CI of roughly ±8 points; smaller sets cannot support fine-grained claims.

**Answerable questions** – cover: definitions, lists/enumerations, comparisons, numeric facts, explanations, and *multi-page* questions. Write them from the book's content (not from the model's output). Annotate:
* `gold_pages` – **1-based PDF page indices** (the number in the PDF viewer's page box; *not* the printed page) of every page needed to answer;
* `key_points` – atomic facts a correct answer must contain (3–5 short phrases, copied/paraphrased from the book);
* `reference_answer` – 1–3 sentence model answer.

**Unanswerable questions** – four kinds, in roughly equal numbers: (a) out-of-domain, (b) same topic but fact absent from the book (“near-domain”), (c) false-premise, (d) requiring current/external facts. Type (b) and (d) are the hard ones; they test whether the system *understands absence* rather than merely detecting off-topic words.

**Telugu questions** – written by a **native Telugu speaker**, not machine-translated; ideally *paired* with English questions so the language gap can be measured on identical content. Keep some with English technical terms in Latin script (code-mixing is how students ask).

**Quality control** – two annotators label answerability and gold pages independently; report Cohen's κ for answerability and page-overlap agreement; resolve by discussion. Freeze the dataset before looking at system outputs. Split into **dev** (threshold calibration, prompt tuning) and **test** (reported once).

## 4. Metrics (all implemented in `evaluation/metrics.py` and `runner.py`)
Relevance for retrieval is at **page level**: a retrieved chunk is relevant if any of its PDF pages is in `gold_pages`.

| Metric | Definition |
|---|---|
| Precision@K | relevant chunks in top-K / K |
| Recall@K | \|gold pages covered by the top-K chunks\| / \|gold pages\| |
| MRR | mean of 1 / rank of the first relevant chunk (0 if none) |
| Retrieval latency | wall-clock ms per retrieval incl. query embedding (cache cleared); mean, p50, p95 |
| Answer correctness | key-point recall: share of `key_points` covered by the answer (a point is covered if ≥ 80 % of its stemmed content terms occur in the answer). Abstaining on an answerable question scores 0. Secondary: token-F1 vs `reference_answer`. |
| Faithfulness | share of answer claims judged **Supported** by the textbook. Evidence is found by retrieving with the *claim text itself* from the whole book (same for all four systems), so it measures “is this claim in the book?” independently of each system's own retrieval |
| Unsupported-claim rate | unsupported claims / all claims over non-abstained answers (micro-average) |
| Citation validity | share of cited passage ids that were actually retrieved (detects invented citations) |
| Citation precision | share of cited PDF pages that are gold pages |
| Citation support | share of (claim, cited passage) pairs where the cited passage really supports the claim |
| Abstention P / R / F1 | positive class = *should abstain* (unanswerable). TP: unanswerable & abstained; FP: answerable & abstained; FN: unanswerable & answered. Also reported: false-abstention rate (abstained / answerable) and answer rate |

Confidence intervals: percentile bootstrap (`bootstrap_ci`, 1 000 resamples) for correctness; for **comparing systems** use `paired_bootstrap_diff` on `per_question.csv` columns (same questions, paired), e.g.

```python
import pandas as pd
from textbookqa.evaluation.metrics import paired_bootstrap_diff
df = pd.read_csv("results/<run>/per_question.csv"); ans = df[df.answerable]
a = ans[ans.system == "hybrid_verified"].set_index("id")["correctness"]
b = ans[ans.system == "hybrid_rag"].set_index("id")["correctness"]
print(paired_bootstrap_diff(a.values, b.loc[a.index].values))
```

## 5. Procedure
1. `python scripts/build_index.py book.pdf` (record the `doc_id`, chunk count, warnings).
2. Set `EMBEDDING_BACKEND=e5` and the Gemini key; `GEMINI_MIN_INTERVAL_SECONDS` according to your quota; temperature is fixed at 0 in code.
3. **Calibrate** on the dev set only: `python scripts/calibrate_thresholds.py --pdf book.pdf --dataset dev.json`, put the values in `.env`.
4. **Retrieval study (RQ1, RQ4):** `scripts/run_evaluation.py ... --modes semantic_rag hybrid_rag` yields the retrieval comparison table (dense vs BM25 vs hybrid) by language.
5. **End-to-end study (RQ2, RQ3):** run all four systems on the **test** set once. Add `--llm-judge` to judge faithfulness with Gemini instead of the lexical verifier.
6. **Human validation:** randomly sample ≥ 40 answers per system; two humans grade correctness (0/1/2) and faithfulness per claim; report agreement and the correlation between human and automatic metrics. This validates the proxies.
7. Archive `results/<run>/` (report.md, CSVs, charts, `summary.json`).

## 6. Ablations worth reporting
RRF `k` and weights; `top_k` (3/5/8); chunk size/overlap; sufficiency off/on and each signal separately (coverage, dense floor, LLM judge); lexical vs LLM verifier; `multilingual-e5-base` vs `-small`; Telugu translation Gemini vs glossary vs none.

## 7. Threats to validity (state them in the paper)
* **Proxy metrics:** key-point recall and lexical verification mis-score paraphrases; validate with humans.
* **Circularity:** system 4 uses a verifier; faithfulness is measured with an independent evidence search but the same verifier family unless `--llm-judge` or human grading is used.
* **Data contamination:** Gemini may have seen the textbook (affects S1 vs S2–S4); prefer a book/edition unlikely to be in training data or report this limitation.
* **Annotation bias:** questions written by the same person who tuned the system; use dev/test split and external annotators.
* **Single book, single domain, small n;** results may not transfer.
* **Telugu:** translation quality of the Telugu questions, the offline glossary and Gemini affects results.
* **Model drift:** hosted LLM versions change; record the exact model string and run dates.

## 8. Reporting template (fill only with real numbers)
| System | Correctness [95 % CI] | Faithfulness | Unsupported claim rate | Citation precision | Abstention P / R / F1 | False-abstention | Latency p50 (ms) |
|---|---|---|---|---|---|---|---|
| S1 Gemini no RAG | | n/a* | | n/a | | | |
| S2 Semantic RAG | | | | | | | |
| S3 Hybrid RAG | | | | | | | |
| S4 Hybrid + verification | | | | | | | |

\* faithfulness for S1 is measured against the textbook and is expected to be low even for correct world knowledge.

## 9. Ethics and reproducibility
Use only texts you may legally process; do not publish copyrighted excerpts beyond fair-use quotations; never publish API keys; share code, dataset (if licensing allows), `summary.json` and package versions (`pip freeze`). Fixed seeds are used for bootstrap resampling and calibration splits.
