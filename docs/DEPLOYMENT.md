# Deployment guide

> **Status:** none of the deployment recipes below could be executed by the author (the build environment had no Docker, no hosting accounts and no access to Hugging Face / Gemini). Local startup was tested (Streamlit server boots and reports healthy – see `docs/TESTING_REPORT.md`). Treat the recipes as carefully prepared but **untested**; the “Troubleshooting” table lists the likely snags.

## 1. Which hosting architecture fits?

The app is a **stateful Python server**: Streamlit keeps a long-lived (WebSocket) connection per user, loads PyTorch + a ~1 GB embedding model into RAM, keeps FAISS indexes in memory and stores uploaded PDFs/indexes on disk.

| Platform | Fits? | Why / why not |
|---|---|---|
| **Vercel** (Python functions) | **No** for the backend | Serverless functions are stateless and short-lived, have a deployment-bundle size cap (documented at 250 MB uncompressed for functions; check Vercel's current limits page for Python), and no persistent disk. PyTorch + sentence-transformers + FAISS + a 1 GB model exceed this, and Streamlit needs a persistent server process. **Vercel is fine for a static landing page** – included in `deploy/vercel-landing/`. |
| **Streamlit Community Cloud** | **Yes – best free demo** | Connects straight to GitHub, free. Documented limits: roughly **0.7–2.7 GB RAM, up to 2 CPU cores**, apps sleep after ~12 h without traffic, **filesystem is ephemeral** (uploaded books/indexes vanish on restart), limits may change without notice. If memory is tight use `EMBEDDING_MODEL=intfloat/multilingual-e5-small` (≈ ¼ of the size of base). |
| **Render (Docker)** | **Yes – best “real” deployment** | Runs the `Dockerfile`; a **paid** instance with ≥ 2 GB RAM and a **persistent disk** (free web services cannot attach a disk, have 512 MB RAM and spin down after 15 min idle). Plan IDs were renamed in 2026 – pick a ≥ 2 GB plan in the dashboard if `render.yaml`'s `plan: standard` is rejected. |
| **Hugging Face Spaces** | Possible, check terms | Good for ML demos and fast model downloads, but Docker/Gradio Spaces were documented as requiring a paid plan when this guide was written. Verify the current rules before relying on it. |
| **Railway / Fly.io / a VPS / your college server** | **Yes** | Run the same Docker image. A ≥ 4 GB RAM VM gives comfortable headroom. |
| **Your laptop + a tunnel** (e.g. Cloudflare Tunnel, ngrok) | Yes for a viva demo | No hosting needed; nobody can use it when your laptop is off. |

**Recommended path for a final-year project:**
1. **Demo link for GitHub/CV:** Streamlit Community Cloud (free).
2. **Optional:** the static Vercel landing page pointing at it (nice URL, project description).
3. **If you need persistence / more RAM:** Render Docker with a disk.

### Cost and abuse warning
The app has **no login and no rate limiting**. If you configure *your* `GEMINI_API_KEY` on a public deployment, anyone with the link can spend your quota. Options: keep the app **private** (Streamlit Cloud lets you restrict viewers), deploy without a key (offline extractive mode; visitors can paste their own key in the sidebar – it lives only in their session), or put a spending limit on the key.

Also: **do not put a copyrighted textbook in a public repository or public demo.**

## 2. Streamlit Community Cloud (free)

1. Push the project to GitHub (`docs/GITHUB_UPLOAD.md`). `requirements.txt` must be at the repository root (it is).
2. Go to https://share.streamlit.io → sign in with GitHub → **Create app → Deploy a public app from GitHub**.
3. Repository: yours · Branch: `main` · **Main file path: `app/streamlit_app.py`**.
4. **Advanced settings:** Python **3.12**; **Secrets** – paste (see `.streamlit/secrets.toml.example`):
   ```toml
   GEMINI_API_KEY = "your-key"
   EMBEDDING_BACKEND = "e5"
   # EMBEDDING_MODEL = "intfloat/multilingual-e5-small"   # uncomment if the app runs out of memory
   ```
5. **Deploy.** The first build installs PyTorch and the first run downloads the model – several minutes.
6. Open the app → **Load the sample textbook** to confirm it works, then upload your PDF (you must re-upload after the app restarts because storage is ephemeral).

## 3. Render with Docker

1. Push to GitHub. In Render: **New + → Blueprint** → select the repo (it reads `render.yaml`).
2. When asked, enter `GEMINI_API_KEY` (marked `sync: false`, so it is never stored in git).
3. Ensure the instance has **≥ 2 GB RAM** (4 GB is more comfortable for `multilingual-e5-base`) and the disk is attached at `/data`.
4. Deploy. Health check path is `/_stcore/health`. The container listens on Render's `$PORT`.

Equivalent manual route: *New + → Web Service → Docker*, add env vars from `.env.example`, add a Disk mounted at `/data`.

## 4. Run the Docker image anywhere
```bash
docker build -t textbook-qa .
docker run -p 8501:8501 -e GEMINI_API_KEY=your-key -e EMBEDDING_BACKEND=e5 -v textbookqa-data:/data textbook-qa
```
Open http://localhost:8501. The named volume keeps uploaded books, indexes and the downloaded model across restarts.

## 5. Optional: Vercel landing page
1. Deploy the Streamlit app first and copy its URL.
2. Edit `deploy/vercel-landing/config.js`: `window.APP_CONFIG = { appUrl: "https://your-app-url" };` and commit.
3. Vercel → **Add New → Project** → import the repository → **Root Directory: `deploy/vercel-landing`** → Framework preset **Other** → Deploy.

How the services connect: Vercel serves only static HTML/JS; the button links to the Streamlit app. They share nothing else – no API, CORS or secrets are involved.

## 6. Environment variables on hosts
Never put keys in the repository. Use *Secrets* (Streamlit), *Environment* (Render/Railway), or `-e` flags (Docker). Variables are documented in `.env.example`. After changing `EMBEDDING_MODEL`, documents must be re-uploaded (indexes are tied to the embedder; the UI warns you).

## 7. Troubleshooting
| Symptom | Likely cause / fix |
|---|---|
| “Oh no / resource limits” on Streamlit Cloud | Not enough RAM. Use `multilingual-e5-small`; upload smaller books; reboot the app |
| Build fails at the PyTorch line | Remove the `--extra-index-url` line from `requirements.txt` (default PyTorch build) or pin `torch` to a CPU wheel version |
| Sidebar: “Offline TEST embedder” | Model could not be downloaded/loaded. Set `EMBEDDING_BACKEND=e5` to surface the real error in the logs |
| Uploaded books disappear | Ephemeral storage – use a persistent disk/volume (Render/Docker) |
| Very slow first question | Model loading; later questions are fast |
| Gemini 429 | Rate limit; set `GEMINI_MIN_INTERVAL_SECONDS`, use a paid key |
