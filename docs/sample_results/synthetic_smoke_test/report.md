# Evaluation report: synthetic_sample_cloud_computing

> **SYNTHETIC SMOKE-TEST RESULTS - NOT RESEARCH RESULTS. These numbers only show that the software runs end to end (synthetic sample dataset/textbook; offline test-only embedder (not multilingual-e5)). Do not cite them as evidence about RAG quality.**

- Result type: `synthetic_smoke_test`
- Dataset type: `synthetic_sample`; textbook: `sample_cloud_computing.pdf` (doc id `0c1d22c8dfaf`)
- Embedder: `offline-hashing-1024` (test-only: True)
- Gemini: `not used`; generators: {'grounded': 'extractive-offline', 'no_rag': 'n/a'}
- Systems run: semantic_rag, hybrid_rag, hybrid_verified
- Started/finished (UTC): 2026-12-22T08:34:28+00:00 / 2026-12-22T08:34:42+00:00

## Skipped systems

- `no_rag`: requires a Gemini API key (GEMINI_API_KEY)

## Answer quality

| system | n_questions | correctness | faithfulness | unsupported_claim_rate | citation_validity | citation_precision | citation_support |
|---|---|---|---|---|---|---|---|
| 2. Semantic RAG | 52 | 0.692 | 1.000 | 0.000 | 1.000 | 0.876 | 1.000 |
| 3. Hybrid RAG | 52 | 0.705 | 1.000 | 0.000 | 1.000 | 0.863 | 1.000 |
| 4. Hybrid + verification | 52 | 0.705 | 1.000 | 0.000 | 1.000 | 0.850 | 1.000 |

## Abstention (positive class = should abstain)

| system | answer_rate | abstention_precision | abstention_recall | abstention_f1 | false_abstention_rate |
|---|---|---|---|---|---|
| 2. Semantic RAG | 0.750 | 1.000 | 1.000 | 1.000 | 0.000 |
| 3. Hybrid RAG | 0.788 | 1.000 | 0.846 | 0.917 | 0.000 |
| 4. Hybrid + verification | 0.788 | 1.000 | 0.846 | 0.917 | 0.000 |

## Retrieval metrics and latency per system

| system | precision@5 | recall@5 | mrr | latency_mean_ms | latency_p50_ms | latency_p95_ms |
|---|---|---|---|---|---|---|
| 2. Semantic RAG | 0.333 | 1.000 | 0.910 | 5.521 | 5.010 | 8.640 |
| 3. Hybrid RAG | 0.344 | 1.000 | 0.987 | 5.659 | 5.324 | 8.902 |
| 4. Hybrid + verification | 0.344 | 1.000 | 0.987 | 46.492 | 48.626 | 86.872 |

## Retrieval-only comparison (dense vs BM25 vs hybrid RRF)

| method | n | mrr | latency_mean_ms | latency_p95_ms | p@1 | p@3 | p@5 | p@10 | r@1 | r@3 | r@5 | r@10 | hit@1 | hit@3 | hit@5 | hit@10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dense | 39 | 0.910 | 0.327 | 0.487 | 0.821 | 0.530 | 0.333 | 0.179 | 0.795 | 1.000 | 1.000 | 1.000 | 0.821 | 1.000 | 1.000 | 1.000 |
| sparse | 39 | 0.987 | 0.167 | 0.267 | 0.974 | 0.564 | 0.344 | 0.177 | 0.949 | 1.000 | 1.000 | 1.000 | 0.974 | 1.000 | 1.000 | 1.000 |
| hybrid | 39 | 0.987 | 0.727 | 1.285 | 0.974 | 0.530 | 0.344 | 0.182 | 0.949 | 1.000 | 1.000 | 1.000 | 0.974 | 1.000 | 1.000 | 1.000 |

## Settings

```json
{
  "top_k": 5,
  "candidate_k": 30,
  "rrf_k": 60,
  "dense_weight": 1.0,
  "sparse_weight": 1.0,
  "min_query_coverage": 0.5,
  "min_dense_similarity": null,
  "supported_threshold": 0.75,
  "partial_threshold": 0.4,
  "min_supported_ratio": 0.5,
  "chunk_params": {
    "max_words": 180,
    "min_words": 40,
    "overlap_words": 30
  }
}
```

## Limitations

- Answer correctness is a key-point-recall proxy and faithfulness uses a verifier (lexical unless an LLM judge is enabled); confirm with human grading or an LLM judge before publishing.
- Small datasets give wide confidence intervals; report n and CIs.
- No Gemini key: the offline extractive generator replaced Gemini in systems 2-4 and system 1 was skipped.
