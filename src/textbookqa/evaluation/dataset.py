"""Evaluation dataset format (JSON or CSV) with validation.

Page numbers in ``gold_pages`` are **1-based PDF page indices** (the number shown by a PDF viewer's
page box), not printed page labels.

JSON::

    {"dataset_name": "...", "dataset_type": "real_annotated" | "synthetic_sample",
     "textbook": "file.pdf", "description": "...",
     "questions": [{"id": "q1", "question": "...", "language": "en", "answerable": true,
                    "reference_answer": "...", "key_points": ["...", "..."],
                    "gold_pages": [12, 13], "category": "definition"}]}

CSV columns: ``id,question,language,answerable,reference_answer,key_points,gold_pages,category`` where
``key_points`` is separated by ``|`` and ``gold_pages`` by ``,`` (or ``;``).
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

from ..language.detect import detect_language

DATASET_TYPES = {"synthetic_sample", "real_annotated", "user_provided"}


class DatasetError(ValueError):
    pass


@dataclass
class EvalQuestion:
    id: str
    question: str
    answerable: bool
    language: str = "en"
    reference_answer: str = ""
    key_points: list[str] = field(default_factory=list)
    gold_pages: list[int] = field(default_factory=list)
    category: str = ""


@dataclass
class EvalDataset:
    name: str
    questions: list[EvalQuestion]
    dataset_type: str = "user_provided"
    textbook: str = ""
    description: str = ""
    warnings: list[str] = field(default_factory=list)

    @property
    def n_answerable(self) -> int:
        return sum(q.answerable for q in self.questions)

    @property
    def n_unanswerable(self) -> int:
        return len(self.questions) - self.n_answerable

    def subset(self, ids: set[str] | None = None, language: str | None = None, limit: int | None = None) -> "EvalDataset":
        qs = [q for q in self.questions if (ids is None or q.id in ids) and (language in (None, "all") or q.language == language)]
        if limit:
            qs = qs[:limit]
        return EvalDataset(self.name, qs, self.dataset_type, self.textbook, self.description, self.warnings)


def _truthy(v) -> bool:
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in {"1", "true", "yes", "y", "answerable"}


def _pages(v) -> list[int]:
    if v in (None, ""):
        return []
    if isinstance(v, (list, tuple)):
        return [int(x) for x in v]
    return [int(x) for x in str(v).replace(";", ",").split(",") if x.strip()]


def _question_from_dict(d: dict) -> EvalQuestion:
    kp = d.get("key_points", [])
    if isinstance(kp, str):
        kp = [x.strip() for x in kp.split("|") if x.strip()]
    try:
        gold = _pages(d.get("gold_pages"))
    except ValueError as exc:
        raise DatasetError(f"Question {d.get('id')!r}: gold_pages must be integers ({exc}).") from exc
    q = str(d.get("question", "")).strip()
    lang = str(d.get("language") or "").strip().lower() or detect_language(q).code
    return EvalQuestion(
        id=str(d.get("id", "")).strip(), question=q, answerable=_truthy(d.get("answerable", True)), language=lang,
        reference_answer=str(d.get("reference_answer", "") or "").strip(), key_points=list(kp), gold_pages=gold,
        category=str(d.get("category", "") or ""),
    )


def validate(ds: EvalDataset) -> list[str]:
    """Raise :class:`DatasetError` for fatal problems; return a list of non-fatal warnings."""
    if not ds.questions:
        raise DatasetError("The dataset has no questions.")
    warnings: list[str] = []
    seen = set()
    for q in ds.questions:
        if not q.id:
            raise DatasetError("Every question needs a non-empty 'id'.")
        if q.id in seen:
            raise DatasetError(f"Duplicate question id: {q.id!r}")
        seen.add(q.id)
        if not q.question:
            raise DatasetError(f"Question {q.id!r} has empty text.")
        if q.answerable:
            if not q.gold_pages:
                warnings.append(f"{q.id}: answerable question without gold_pages (retrieval metrics skipped for it).")
            if not q.key_points and not q.reference_answer:
                warnings.append(f"{q.id}: answerable question without key_points/reference_answer (correctness cannot be computed).")
        elif q.gold_pages:
            warnings.append(f"{q.id}: unanswerable question lists gold_pages (ignored).")
    if ds.n_unanswerable == 0:
        warnings.append("No unanswerable questions: abstention precision/recall/F1 are not meaningful.")
    if ds.n_answerable == 0:
        warnings.append("No answerable questions: retrieval and answer-quality metrics are not available.")
    ds.warnings = warnings
    return warnings


def load_dataset(path: str | Path) -> EvalDataset:
    p = Path(path)
    if not p.exists():
        raise DatasetError(f"Dataset file not found: {p}")
    suffix = p.suffix.lower()
    try:
        if suffix == ".json":
            raw = json.loads(p.read_text(encoding="utf-8"))
            meta = raw if isinstance(raw, dict) else {}
            items = raw.get("questions", []) if isinstance(raw, dict) else raw
            ds = EvalDataset(
                name=str(meta.get("dataset_name", p.stem)), questions=[_question_from_dict(d) for d in items],
                dataset_type=str(meta.get("dataset_type", "user_provided")), textbook=str(meta.get("textbook", "")),
                description=str(meta.get("description", "")),
            )
        elif suffix == ".csv":
            with p.open("r", encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            ds = EvalDataset(name=p.stem, questions=[_question_from_dict(r) for r in rows])
        else:
            raise DatasetError("Unsupported dataset format; use .json or .csv")
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise DatasetError(f"Could not parse dataset: {exc}") from exc
    if ds.dataset_type not in DATASET_TYPES:
        raise DatasetError(f"dataset_type must be one of {sorted(DATASET_TYPES)}, got {ds.dataset_type!r}")
    validate(ds)
    return ds
