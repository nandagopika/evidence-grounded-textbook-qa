import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def run_script(args, tmp_path, timeout=180):
    env = {**os.environ, "EMBEDDING_BACKEND": "offline", "GEMINI_API_KEY": "", "GOOGLE_API_KEY": "", "DATA_DIR": str(tmp_path / "data"),
           "RESULTS_DIR": str(tmp_path / "results"), "LOG_DIR": str(tmp_path / "logs"), "PYTHONIOENCODING": "utf-8"}
    return subprocess.run([sys.executable, *args], cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout, encoding="utf-8")


def test_check_environment_script_passes(tmp_path):
    r = run_script(["scripts/check_environment.py"], tmp_path)
    assert r.returncode == 0 and "ALL REQUIRED CHECKS PASSED" in r.stdout and "GEMINI_API_KEY set: False" in r.stdout


def test_ask_script_english_and_telugu_and_refusal(tmp_path):
    r = run_script(["scripts/ask.py", "--sample", "--no-llm", "What is a hypervisor?"], tmp_path)
    assert r.returncode == 0 and "software layer" in r.stdout and "CITATIONS:" in r.stdout and "PDF p. 8" in r.stdout
    te = run_script(["scripts/ask.py", "--sample", "--no-llm", "లోడ్ బ్యాలెన్సింగ్ ఎలా పనిచేస్తుంది?"], tmp_path)
    assert te.returncode == 0 and "language: te" in te.stdout and "load balancer" in te.stdout.lower()
    no = run_script(["scripts/ask.py", "--sample", "--no-llm", "What is quantum computing?"], tmp_path)
    assert no.returncode == 0 and "ABSTAINED" in no.stdout and "couldn't find enough evidence" in no.stdout


def test_build_index_and_evaluation_scripts(tmp_path):
    b = run_script(["scripts/build_index.py", "--sample"], tmp_path)
    assert b.returncode == 0 and "20 pages" in b.stdout and "TEST embedder" in b.stdout
    out = tmp_path / "eval"
    e = run_script(["scripts/run_evaluation.py", "--sample", "--limit", "10", "--out", str(out)], tmp_path)
    assert e.returncode == 0 and "NOT RESEARCH RESULTS" in e.stdout and (out / "report.md").exists() and "no_rag" in e.stdout
    c = run_script(["scripts/calibrate_thresholds.py", "--sample"], tmp_path)
    assert c.returncode == 0 and "MIN_QUERY_COVERAGE" in c.stdout


def test_scripts_fail_politely_without_arguments(tmp_path):
    assert run_script(["scripts/build_index.py"], tmp_path).returncode == 2
    assert run_script(["scripts/run_evaluation.py"], tmp_path).returncode == 2


def test_sample_pdf_generation_is_reproducible_in_content(tmp_path):
    from textbookqa.ingestion.pdf_extractor import extract_pdf
    from textbookqa.sample_data.make_pdf import build_sample_pdf
    a = extract_pdf(build_sample_pdf(tmp_path / "a.pdf"))
    b = extract_pdf(ROOT / "data" / "sample" / "sample_cloud_computing.pdf")
    assert [p.text for p in a.pages] == [p.text for p in b.pages] and a.n_pages == 20


# ------------------------------------------------------------------ Streamlit
@pytest.fixture()
def app_env(monkeypatch, tmp_path):
    import streamlit as st
    for k, v in {"DATA_DIR": tmp_path / "d", "RESULTS_DIR": tmp_path / "r", "LOG_DIR": tmp_path / "l"}.items():
        monkeypatch.setenv(k, str(v))
    st.cache_resource.clear()
    yield
    st.cache_resource.clear()


def new_app(path="app/streamlit_app.py"):
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file(str(ROOT / path), default_timeout=90)


def click(at, label):
    next(b for b in at.button if b.label.startswith(label)).click()
    return at.run()


def texts(at):
    return " ".join([m.value for m in at.markdown] + [c.value for c in at.caption] + [w.value for w in at.warning] + [i.value for i in at.info])


def test_app_without_documents_offers_sample_and_then_answers_english(app_env):
    at = new_app().run()
    assert not at.exception and any("Load the sample textbook" in b.label for b in at.button)
    at = click(at, "Load the sample textbook")
    assert not at.exception and at.selectbox and "Ask" in [b.label for b in at.button]
    at.text_area(key="question").set_value("What is a hypervisor?")
    at = click(at, "Ask")
    assert not at.exception and not at.error
    t = texts(at)
    assert "Answer" in t and "Page-level citations" in t and "PDF p. 8" in t and "Claim-level verification" in t
    assert any(df.value.shape[0] >= 1 for df in at.dataframe)


def test_app_telugu_question_and_refusal(app_env):
    at = click(new_app().run(), "Load the sample textbook")
    at.text_area(key="question").set_value("లోడ్ బ్యాలెన్సింగ్ ఎలా పనిచేస్తుంది?")
    at = click(at, "Ask")
    assert not at.exception and "load balancer" in texts(at).lower() and any("Telugu query processing" in e.label for e in at.expander)
    at.text_area(key="question").set_value("క్వాంటం కంప్యూటింగ్‌లో క్యూబిట్ అంటే ఏమిటి?")
    at = click(at, "Ask")
    assert not at.exception and "Insufficient evidence" in texts(at) and "ఆధారాలు" in texts(at)


def test_app_empty_question_shows_friendly_warning(app_env):
    at = click(new_app().run(), "Load the sample textbook")
    at = click(at, "Ask")
    assert not at.exception and any("type a question" in w.value for w in at.warning)


def test_every_page_renders_and_dashboards_work(app_env):
    seed = click(new_app().run(), "Load the sample textbook")   # creates the index under the tmp DATA_DIR
    assert not seed.exception
    for page in ["app/pages/1_Documents.py", "app/pages/4_About_Status.py"]:
        at = new_app(page).run()
        assert not at.exception, page
    docs = new_app("app/pages/1_Documents.py").run()
    assert any("sample_cloud_computing.pdf" in str(df.value.to_dict()) for df in docs.dataframe)
    cmp_ = new_app("app/pages/2_Retrieval_Comparison.py").run()
    assert not cmp_.exception and len(cmp_.dataframe) >= 4 and any("Rank of each chunk" in s.value for s in cmp_.subheader)
    cmp_ = click(cmp_, "Run retrieval comparison")
    assert not cmp_.exception and any("method" in df.value.columns for df in cmp_.dataframe)
    ev = new_app("app/pages/3_Evaluation.py").run()
    assert not ev.exception and any("Synthetic sample dataset" in w.value for w in ev.warning)
    ev.number_input[0].set_value(10)
    ev = click(ev, "Run evaluation")
    assert not ev.exception and ev.session_state["eval_run"].result_type == "synthetic_smoke_test"
    assert any("NOT RESEARCH RESULTS" in e.value for e in ev.error) and len(ev.tabs) == 5


@pytest.mark.slow
def test_streamlit_server_starts_and_reports_healthy(tmp_path):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = {**os.environ, "EMBEDDING_BACKEND": "offline", "GEMINI_API_KEY": "", "DATA_DIR": str(tmp_path / "d"), "LOG_DIR": str(tmp_path / "l"), "RESULTS_DIR": str(tmp_path / "r")}
    proc = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "app/streamlit_app.py", "--server.port", str(port), "--server.headless", "true",
                             "--browser.gatherUsageStats", "false"], cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        ok, body, page = False, "", 0
        for _ in range(60):
            time.sleep(1)
            try:
                body = urllib.request.urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=2).read().decode()
                page = urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=2).status
                ok = True
                break
            except Exception:
                if proc.poll() is not None:
                    break
        assert ok and body.strip() == "ok" and page == 200, proc.stdout.read() if proc.poll() is not None else "server did not become healthy"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
