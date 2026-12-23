# Uploading the project to GitHub

## Before you upload – 2-minute safety checklist
1. There is **no** `.env` file in the folder you upload (only `.env.example`). `.gitignore` already excludes `.env`, `data/uploads/`, `data/indexes/`, `logs/`, `results/`.
2. You are **not** committing a copyrighted textbook PDF. Keep your real book local/private. (The bundled `data/sample/sample_cloud_computing.pdf` is synthetic and safe.)
3. Replace the copyright holder in `LICENSE` with your name; fill in your name/college in the README if you wish.
4. After `git add .` run `git status` and confirm nothing like `.env`, `*.key` or your book is listed.

## Option A – command line (recommended)
1. Create an account at https://github.com, then **New repository**: name `evidence-grounded-textbook-qa`, keep *Add README / .gitignore / licence* **unticked** (the project already has them). Choose Public or Private.
2. In the project folder:
```bash
git init
git add .
git status                      # CHECK: no .env, no real textbook PDF
git commit -m "Initial commit: evidence-grounded textbook QA (RAG)"
git branch -M main
git remote add origin https://github.com/<your-username>/evidence-grounded-textbook-qa.git
git push -u origin main
```
GitHub asks you to sign in (browser pop-up) or to use a *Personal Access Token* as the password – create one under *Settings → Developer settings → Personal access tokens* (give it `repo` scope).

3. Secret scan (should print nothing):
```bash
git grep -n -I -E "AIza[0-9A-Za-z_-]{20,}|api[_-]?key *= *[A-Za-z0-9]{12,}" || echo "no secrets found"
```

## Option B – web upload (no Git)
Repository page → **Add file → Upload files** → drag the *contents* of the folder (not the zip). GitHub accepts up to 100 files per upload; do it in two batches (`src/`+`app/`+`scripts/`, then the rest) if needed. Folders starting with a dot (`.github`, `.streamlit`) may not drag-drop on some systems – create them with *Add file → Create new file* and type `.github/workflows/tests.yml`.

## After uploading
* Add screenshots (see `docs/SCREENSHOTS.md`) and mention them in the README.
* The workflow `.github/workflows/tests.yml` runs the offline test-suite on every push (it has **not** been run by the author – check the *Actions* tab and fix any environment differences).
* Add repository topics: `rag`, `retrieval-augmented-generation`, `faiss`, `bm25`, `streamlit`, `gemini`, `telugu`, `nlp`.
* **If you ever commit a key by mistake:** revoke it immediately in Google AI Studio, then remove it from history (`git filter-repo`) – deleting the file in a new commit is not enough.
* Next: deploy (`docs/DEPLOYMENT.md`).
