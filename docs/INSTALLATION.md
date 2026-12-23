# Installation guide (beginner-friendly)

Works on Windows 10/11, macOS and Linux. You need ~4 GB free disk (PyTorch + the ~1 GB embedding model) and ~4 GB RAM.

## 1. Install the tools
1. **Python 3.12** – https://www.python.org/downloads/ (Windows: tick **“Add python.exe to PATH”**).
2. **Git** (only needed for GitHub) – https://git-scm.com/downloads
3. A code editor such as VS Code (optional).

Check: open a terminal (Windows: *PowerShell*) and run `python --version` → should print 3.12.x (3.10+ should also work).

## 2. Get the project
Unzip `evidence-grounded-textbook-qa.zip` and open a terminal **inside** the unzipped folder
(Windows: right-click the folder → *Open in Terminal*; or `cd path\to\evidence-grounded-textbook-qa`).

## 3. Create a virtual environment and install packages
```bash
python -m venv .venv
# Windows (PowerShell):  .venv\Scripts\Activate.ps1      (if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned)
# Windows (cmd):         .venv\Scripts\activate.bat
# macOS / Linux:         source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```
`requirements.txt` asks for the **CPU-only** PyTorch build (smaller, no GPU needed). If the install of that line fails
(e.g. a corporate proxy blocks `download.pytorch.org`), delete the first non-comment line (`--extra-index-url ...`) and run again – you will get the larger default PyTorch build.

**Lightweight option (no PyTorch, no 1 GB model)** – enough to try the app and run all tests with the offline *test* embedder:
```bash
pip install streamlit pymupdf faiss-cpu numpy pandas scikit-learn matplotlib google-genai python-dotenv pytest
# macOS/Linux: export EMBEDDING_BACKEND=offline      Windows PowerShell: $env:EMBEDDING_BACKEND="offline"
```

## 4. Verify the installation
```bash
python scripts/check_environment.py
```
You should see `ALL REQUIRED CHECKS PASSED`. Missing `sentence-transformers`/`torch` is only a note (offline test embedder will be used).

## 5. Configure (optional but recommended)
```bash
cp .env.example .env        # Windows: copy .env.example .env
```
Edit `.env` with a text editor:
* `GEMINI_API_KEY=` → paste your key from https://aistudio.google.com/ (“Get API key”). Do not share it or commit `.env`.
* `EMBEDDING_BACKEND=e5` once you have the full install and internet (forces the real model; fails loudly if it cannot load).
* `GEMINI_MODEL=` → a comma-separated list of model names to try in order; names change over time – see https://ai.google.dev/gemini-api/docs/models.

Free-tier keys have strict request-per-minute limits. For evaluation runs set `GEMINI_MIN_INTERVAL_SECONDS=6` (or similar) so calls are paced. Responses are cached on disk, so re-runs are cheaper.

## 6. Run
```bash
streamlit run app/streamlit_app.py
```
The browser opens at http://localhost:8501. The **first** start with the real model downloads ~1 GB (once; cached).
Click **Load the sample textbook** (or open **Documents** and upload your own PDF).

## 7. Use your real textbook
1. Obtain a **text-based** PDF of your Cloud Computing textbook legally (a scanned PDF will be rejected with a clear message).
2. **Documents** page → upload → *Index this PDF*. Indexing a 500-page book takes a few minutes the first time on CPU.
3. Ask questions on the home page. Check citations against the book: the app shows the **printed page** and the **PDF page** when they differ.

## 8. Run the tests
```bash
pytest                      # offline tests, about a minute
RUN_LIVE_TESTS=1 pytest -m live        # real Gemini + real e5 (needs key + full install). Windows PowerShell: $env:RUN_LIVE_TESTS=1; pytest -m live
```

## Troubleshooting
| Symptom | Fix |
|---|---|
| `ModuleNotFoundError` | Activate the virtual environment, then `pip install -r requirements.txt` |
| Sidebar says “Offline TEST embedder active” | `sentence-transformers` missing or model download blocked. Install, check internet, set `EMBEDDING_BACKEND=e5` to see the real error |
| “No extractable text … scanned PDF” | The PDF is images only; OCR is not included. Use a text PDF |
| Gemini 429 / quota errors | Free-tier rate limit: set `GEMINI_MIN_INTERVAL_SECONDS`, wait, or use a paid key. The app retries automatically and shows an extractive answer if Gemini keeps failing |
| Gemini “model not found” | Update `GEMINI_MODEL` to current names |
| “indexed with a different embedder” | Re-upload the document (indexes are tied to the embedding model) |
| Port 8501 busy | `streamlit run app/streamlit_app.py --server.port 8502` |
| Logs | `logs/app.log` (API keys are redacted) |
