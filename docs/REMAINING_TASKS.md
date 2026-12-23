# Remaining tasks that need YOU

Tick these off in order. Everything else is already built and tested offline.

## A. Must do (to have a real, complete project)
- [ ] **Get a Gemini API key** – https://aistudio.google.com/ → *Get API key*. Put it in `.env` (`GEMINI_API_KEY=...`). Never commit it. Check current model names at https://ai.google.dev/gemini-api/docs/models and update `GEMINI_MODEL` if needed.
- [ ] **Install the full requirements** (`pip install -r requirements.txt`) so `sentence-transformers`/PyTorch are present, then run with `EMBEDDING_BACKEND=e5` (first run downloads ~1 GB).
- [ ] **Run the live tests** and fix anything that differs from my offline assumptions: `RUN_LIVE_TESTS=1 pytest -m live` (Windows PowerShell: `$env:RUN_LIVE_TESTS=1; pytest -m live`). They were written but **never executed**.
- [ ] **Obtain your Cloud Computing textbook as a text-based PDF** (legally). Upload it on the *Documents* page. Check 20 random pages for extraction problems (headers, tables, two-column layouts).
- [ ] **Create the real evaluation dataset** following `docs/RESEARCH_METHODOLOGY.md` §3 (≥ 100 answerable + ≥ 40 unanswerable, ≥ 30 Telugu). Use PDF page indices for `gold_pages`. Mark `"dataset_type": "real_annotated"`.
- [ ] **Have a native Telugu speaker review** (a) the Telugu sample questions in `data/sample/eval_dataset_sample.json`, (b) the glossary `language/glossary.py`, (c) the Telugu refusal message in `pipelines/qa_pipeline.py`, (d) a few Gemini Telugu answers. They were written by an AI and not reviewed.
- [ ] **Calibrate thresholds** on a dev split: `python scripts/calibrate_thresholds.py --pdf book.pdf --dataset dev.json`; copy the values to `.env`.
- [ ] **Run the real evaluation** (all four systems, test split) and, ideally, `--llm-judge`; add human grading of a sample. Only then fill the results tables in your report/paper.

## B. Should do (polish and deployment)
- [ ] Put your name/college in `LICENSE` and the README.
- [ ] **Take screenshots** (`docs/SCREENSHOTS.md`) and add them to the README.
- [ ] Upload to GitHub (`docs/GITHUB_UPLOAD.md`) and check the *Actions* tab (the CI workflow has never been run).
- [ ] Deploy the demo (`docs/DEPLOYMENT.md`) – **none of the deployment recipes has been executed by me**. If you deploy publicly, do not attach your personal API key (no login/rate limiting exists).
- [ ] Replace the placeholder URL in `deploy/vercel-landing/config.js` if you use the Vercel landing page.
- [ ] Verify every reference before citing it in your report (the outline names papers from memory).

## C. Nice to have
- [ ] Ablations (`RESEARCH_METHODOLOGY.md` §6); a small user study; OCR for scanned books; a cross-encoder re-ranker.

## What is *not* verified (be upfront in your viva)
Live Gemini behaviour · real multilingual-e5 behaviour and retrieval quality · Docker image build · Render/Streamlit Cloud/Vercel deployments · GitHub Actions · UI appearance in a real browser · scanned or very large PDFs · Windows/macOS (tests ran on Linux, Python 3.12.3).
