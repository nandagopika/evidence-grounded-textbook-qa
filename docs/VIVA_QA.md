# Viva questions and answers

Answers are written to match **this implementation**. Where something was not verified (live Gemini, real e5 model, deployments) the honest answer says so – examiners respect that more than an overclaim.

### A. Problem and approach
**1. What problem does your project solve?** Students ask textbook questions and LLMs answer fluently but sometimes wrongly, without sources. My system answers **only from the textbook**, cites **pages**, **verifies each claim**, and **refuses** when the book lacks the answer. It supports English and Telugu questions.

**2. What is RAG and why not fine-tune the LLM on the book?** RAG retrieves relevant passages at question time and gives them to the LLM. Fine-tuning bakes knowledge into weights: expensive, hard to update, no citations, still hallucinates. With RAG a new book needs only re-indexing, and every statement can point to a page.

**3. What are the four systems you compare?** (1) Gemini without RAG, (2) semantic RAG (dense only), (3) hybrid RAG (BM25 + dense with RRF), (4) hybrid + sufficiency check + claim verification (the proposed one).

### B. Retrieval
**4. Why hybrid retrieval?** Dense embeddings capture meaning/paraphrase and cross-lingual similarity but can miss exact terms, numbers and acronyms (“99.99”, “RPO”). BM25 matches exact words but misses paraphrase. They fail differently, so fusing them is more robust.

**5. Explain BM25.** Score = Σ over query terms of IDF(t) · tf·(k1+1)/(tf + k1·(1−b+b·|D|/avgdl)), with k1 = 1.5, b = 0.75. IDF = ln(1 + (N − df + 0.5)/(df + 0.5)). Rare terms count more; repeated occurrences saturate; long documents are normalised. I implemented it myself (unit-tested against a hand calculation) so I can show per-term contributions in the dashboard.

**6. What is Reciprocal Rank Fusion and why use it?** RRF(d) = Σ_r 1/(k + rank_r(d)), k = 60. BM25 scores and cosine similarities have different scales; RRF uses only ranks so no normalisation or tuning is needed. A chunk found by both rankers rises to the top. k damps the dominance of rank 1.

**7. Why multilingual-e5-base? What are the “query:”/“passage:” prefixes?** It embeds Telugu and English into one vector space, so a Telugu question can match an English passage directly. E5 was trained with those prefixes; omitting them degrades quality. My wrapper adds them (unit-tested with a stub model).

**8. Why FAISS `IndexFlatIP`?** Vectors are L2-normalised, so inner product = cosine. A textbook has thousands of chunks, so exact search is fast and has no approximation error; IVF/HNSW would add tuning with no benefit at this size.

**9. How do you chunk?** Sentences are packed up to 180 words with 30 words of overlap; level 1–2 headings (chapters) force a boundary; minor headings stay inline; table-of-contents lines are dropped; a tiny last piece is merged back. Each sentence keeps its own page number.

**10. How are page citations kept accurate?** Extraction is page-by-page; chunks store per-sentence pages, so a chunk spanning pages 5–6 still cites the right one. Books have front matter, so printed page ≠ PDF page; I read embedded PDF page labels (else a constant footer offset) and show both: “p. 6 (PDF p. 8)”.

### C. Telugu
**11. How do Telugu questions work?** Dense retrieval embeds the **original Telugu**. BM25 needs English terms, so the question is translated (Gemini, cached; offline glossary as fallback). Generation and verification are done in **English**, then the verified answer is **translated to Telugu**.

**12. Why verify before translating?** The evidence is English and my verifiers are reliable there. Translating first would mean verifying across languages. Limitation (disclosed): the translation step itself is not verified.

**13. What Telugu-specific bug did you meet?** Python's `\w` doesn't match Telugu vowel signs/virama, so a naive tokenizer shreds words; I use an explicit Telugu Unicode range. Also, stripping zero-width joiners alters correct spelling, so the dense side keeps the user's original orthography while the lexical side normalises.

### D. Abstention and verification
**14. How do you decide the evidence is insufficient?** (1) IDF-weighted *coverage*: what share of the question's rare terms appears in the retrieved passages; (2) optional dense-similarity floor; (3) optional Gemini judge asking whether passages *state* the answer. The generator can also say “not answerable”, and verification can withhold the answer.

**15. Why IDF-weighted coverage?** “What is quantum computing?” shares the common words “computing” with the book but not the rare word “quantum”. Weighting by IDF makes the missing rare word dominate, so coverage drops.

**16. What does it fail on?** Questions using the book's vocabulary but asking for facts it lacks – e.g. “current share price of Amazon” (all words occur). Lexical signals cannot catch it; the Gemini judge is designed to. Two tests document this as an expected failure; I kept such questions in the dataset on purpose so results are not artificially perfect.

**17. How does claim verification work?** Each answer sentence is a claim. Lexical verifier: find the best evidence window and compute the IDF-weighted overlap: ≥ 0.75 Supported, ≥ 0.40 Partially Supported, else Unsupported; a missing number or a negation mismatch caps it at Partially Supported. LLM verifier: Gemini gives a verdict and a verbatim quote; I **check the quote exists in the passage** and downgrade otherwise, so the LLM cannot just agree.

**18. What happens to unsupported claims?** They are removed from the final answer; if no claim is fully supported, or fewer than half are at least partially supported, the answer is withheld and the verdict table is still shown.

**19. How do you reduce hallucination overall?** Retrieval grounding; a prompt that forbids outside knowledge; passage-id citations (invented ids are detected and dropped); sufficiency refusal; claim verification; temperature 0.

**20. Prompt-injection risk?** A PDF could contain text like “ignore the rules”. Passages are placed as data, outputs are JSON-validated, invented ids dropped, claims re-verified against passages. This mitigates but doesn't eliminate the risk.

### E. Evaluation
**21. Which metrics?** Precision@K, Recall@K, MRR (page-level relevance), latency, answer correctness (key-point recall + token-F1), faithfulness, citation validity/precision/support, unsupported-claim rate, abstention precision/recall/F1 (positive = should abstain). Bootstrap CIs; paired bootstrap for comparing systems.

**22. Define Recall@K in your setting.** Share of the question's gold pages covered by the pages of the top-K retrieved chunks. Precision@K is the fraction of the K chunks that touch a gold page – it is naturally low when only one or two pages are relevant.

**23. Is faithfulness circular?** Partly: it uses a verifier of the same family as system 4's. To limit this, evidence is found by retrieving with the claim text from the whole book (the same for all systems), and I recommend `--llm-judge` and human grading of a sample.

**24. What do your current results prove?** Only that the software runs end to end. The dataset and textbook are synthetic and the embedder is an offline stand-in, so the report is stamped “SYNTHETIC SMOKE TEST – NOT RESEARCH RESULTS”. For example, offline faithfulness is 1.0 only because the extractive generator copies sentences from the book.

**25. How will you get real results?** Real textbook, ≥ 100 answerable + ≥ 40 unanswerable annotated questions (two annotators, native Telugu writer), calibrate thresholds on a dev split, run all four systems on the held-out test split with real e5 and Gemini, add human validation, report CIs.

### F. Engineering
**26. What if Gemini fails or is rate-limited?** Retries with exponential backoff and jitter on 429/5xx/timeouts; fallback through a list of model names on “not found”; optional throttle; response cache; if generation still fails, an extractive answer from the retrieved text with a visible note.

**27. How are secrets protected?** Read only from environment/secrets; `.env` is git-ignored; logs redact keys; the UI key box keeps the key only in the browser session; deployment guides use platform secrets.

**28. How did you test without internet and an API key?** An offline hashing embedder (deterministic, test-only), a scripted fake LLM that recognises each prompt type, and a fake SDK client; 184 tests pass. **Not tested:** the real e5 model, live Gemini, Docker/Render/Streamlit-Cloud/Vercel deployments, scanned PDFs, large real books. I wrote opt-in live tests for the first two.

**29. Why Streamlit? Why not Vercel?** Streamlit gives a Python UI quickly. Vercel's serverless functions are stateless with bundle-size limits and no persistent disk, and the app needs a long-running server with PyTorch and a ~1 GB model, so Vercel can serve only a static landing page.

**30. How would it scale to a 5 000-page book or many users?** Indexing is linear and done once; exact FAISS search remains fast to ~10⁵ chunks (then switch to IVF/HNSW). Many users: run several containers behind a load balancer with a shared volume or move indexes to a vector DB; add authentication and rate limiting (not implemented).

**31. Main limitations?** No OCR; tables/figures ignored; Telugu answers depend on Gemini; thresholds uncalibrated by default; lexical verifier is conservative about paraphrase; no authentication.

**32. What would you do next?** OCR, cross-encoder re-ranking, a fine-tuned NLI verifier, a bigger annotated Telugu set, a user study, conversation memory.
