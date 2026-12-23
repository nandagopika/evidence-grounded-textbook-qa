"""Shared fixtures. Tests never call the network: embeddings use the offline test embedder and the
LLM is a scripted fake. Environment variables are sanitised so a developer's real .env cannot leak in."""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from textbookqa.config import load_settings  # noqa: E402
from textbookqa.indexing.embeddings import OfflineHashingEmbedder  # noqa: E402
from textbookqa.indexing.index_manager import build_index  # noqa: E402
from textbookqa.ingestion.pdf_extractor import extract_pdf  # noqa: E402
from textbookqa.pipelines.factory import build_pipeline  # noqa: E402
from textbookqa.sample_data.make_pdf import build_sample_pdf  # noqa: E402

SAMPLE_PDF = ROOT / "data" / "sample" / "sample_cloud_computing.pdf"
SAMPLE_DATASET = ROOT / "data" / "sample" / "eval_dataset_sample.json"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    monkeypatch.setenv("EMBEDDING_BACKEND", "offline")


@pytest.fixture(scope="session")
def sample_pdf() -> Path:
    if not SAMPLE_PDF.exists():
        build_sample_pdf(SAMPLE_PDF)
    return SAMPLE_PDF


@pytest.fixture(scope="session")
def settings(tmp_path_factory):
    data = tmp_path_factory.mktemp("data")
    s = load_settings(env={"DATA_DIR": str(data), "RESULTS_DIR": str(data / "results"), "LOG_DIR": str(data / "logs")}, load_env_file=False)
    s.ensure_dirs()
    return s


@pytest.fixture(scope="session")
def extracted(sample_pdf):
    return extract_pdf(sample_pdf)


@pytest.fixture(scope="session")
def embedder():
    return OfflineHashingEmbedder()


@pytest.fixture(scope="session")
def index(extracted, embedder, settings):
    return build_index(extracted, embedder, settings)


@pytest.fixture()
def pipeline(index, settings):
    return build_pipeline(index, settings, use_llm=False)


# ---------------------------------------------------------------------------------------------
# A scripted stand-in for Gemini that recognises each prompt type by its system instruction.
# ---------------------------------------------------------------------------------------------
import json  # noqa: E402

from textbookqa.generation.llm import ScriptedLLM  # noqa: E402


@pytest.fixture()
def fake_gemini():
    """Factory: ``fake_gemini(grounded=..., sufficiency=..., verdicts=..., ...)`` -> ScriptedLLM."""

    def make(grounded=None, sufficiency=None, verdicts=None, te_to_en="What is a hypervisor?", en_to_te="హైపర్‌వైజర్ అనేది వర్చువల్ మెషిన్‌లను సృష్టించే సాఫ్ట్‌వేర్ పొర. [p. 6 (PDF p. 8)]", no_rag="A hypervisor manages virtual machines.", fail=()):
        def responder(prompt, meta):
            sysmsg = meta.get("system") or ""
            kind = ("grounded" if sysmsg.startswith("You are a careful teaching assistant") else
                    "sufficiency" if sysmsg.startswith("You judge whether") else
                    "verify" if sysmsg.startswith("You are a strict fact-checking") else
                    "te_en" if sysmsg.startswith("You translate Telugu questions") else
                    "en_te" if sysmsg.startswith("You translate English textbook answers") else
                    "no_rag" if sysmsg.startswith("You are a teaching assistant answering") else "other")
            if kind in fail:
                return RuntimeError("scripted failure") if False else __import__("textbookqa.generation.llm", fromlist=["LLMError"]).LLMError("scripted LLM failure")
            if kind == "grounded":
                return json.dumps(grounded if grounded is not None else {"answerable": True, "sentences": [{"text": "A hypervisor is the software layer that creates and runs virtual machines.", "passages": ["P1"]}]})
            if kind == "sufficiency":
                return json.dumps(sufficiency if sufficiency is not None else {"answerable": True, "reason": "stated"})
            if kind == "verify":
                return json.dumps({"verdicts": verdicts} if verdicts is not None else {"verdicts": [
                    {"claim": 1, "verdict": "supported", "passage": "P1", "quote": "is the software layer that creates and runs virtual machines", "reason": "stated"}]})
            if kind == "te_en":
                return te_to_en
            if kind == "en_te":
                return en_to_te
            if kind == "no_rag":
                return no_rag
            return "{}"

        return ScriptedLLM(responder, name="scripted-gemini")

    return make
