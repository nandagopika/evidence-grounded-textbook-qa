# How to take the screenshots for the README (≈ 5 minutes)

No screenshots are bundled because the environment where this project was built had no browser, and fabricated images would be dishonest. To create real ones:

1. `streamlit run app/streamlit_app.py` and open http://localhost:8501.
2. Use your OS tool (Windows: **Win + Shift + S**; macOS: **Cmd + Shift + 4**; Linux: **PrtSc**) and save PNGs to `docs/images/`.

| File name | What to capture |
|---|---|
| `ui_ask_english.png` | Ask page: *What is a hypervisor?* with answer, page citations and the claim-verification table |
| `ui_ask_telugu.png` | A Telugu question (e.g. `లోడ్ బ్యాలెన్సింగ్ ఎలా పనిచేస్తుంది?`) with the “Telugu query processing” expander open |
| `ui_refusal.png` | *What is quantum computing and how do qubits work?* → “Insufficient evidence” with the sufficiency signals expanded |
| `ui_documents.png` | Documents page after loading the sample / your book |
| `ui_retrieval_comparison.png` | Retrieval comparison: the three columns + rank table |
| `ui_evaluation.png` | Evaluation page after a run (keep the red “SYNTHETIC SMOKE-TEST” banner visible if you use the sample) |

3. Add them to the README, e.g. `![Ask page](docs/images/ui_ask_english.png)`.
4. **Hide secrets:** make sure the sidebar API-key box is closed/empty in every screenshot.
