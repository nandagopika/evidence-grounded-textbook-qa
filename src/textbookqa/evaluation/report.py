"""Persist an :class:`EvaluationRun` (JSON, CSV, Markdown report, PNG charts)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from .runner import EvaluationRun  # noqa: E402

SYSTEM_LABELS = {
    "no_rag": "1. Gemini (no RAG)", "semantic_rag": "2. Semantic RAG", "hybrid_rag": "3. Hybrid RAG", "hybrid_verified": "4. Hybrid + verification",
}


def df_to_markdown(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    if df is None or df.empty:
        return "_(no data)_"
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, float):
                cells.append("n/a" if math.isnan(v) else floatfmt.format(v))
            else:
                cells.append(str(v).replace("|", "\\|"))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _label_bars(ax) -> None:
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=7, padding=1)


def _bar(ax, df, cols, title, labels=None):
    sub = df.set_index("system")[cols].rename(index=SYSTEM_LABELS)
    sub.plot(kind="bar", ax=ax, rot=15)
    _label_bars(ax)
    ax.set_title(title)
    ax.set_ylim(0, 1.3)
    ax.legend(fontsize=7, loc="upper center", ncol=len(cols), frameon=False)
    ax.set_xlabel("")


def save_charts(run: EvaluationRun, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = "SYNTHETIC SMOKE TEST - NOT RESEARCH RESULTS" if run.result_type == "synthetic_smoke_test" else run.dataset_name
    paths = []
    if not run.summary.empty:
        fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
        _bar(axes[0], run.summary, ["correctness", "faithfulness", "citation_precision"], "Answer quality")
        _bar(axes[1], run.summary, ["abstention_precision", "abstention_recall", "abstention_f1"], "Abstention (positive = should abstain)")
        _bar(axes[2], run.summary, ["unsupported_claim_rate", "false_abstention_rate"], "Error rates (lower is better)")
        fig.suptitle(stamp, color="crimson" if run.result_type == "synthetic_smoke_test" else "black", fontsize=11)
        fig.tight_layout()
        p = out_dir / "answer_quality.png"
        fig.savefig(p, dpi=140)
        plt.close(fig)
        paths.append(p)
    if not run.retrieval_summary.empty:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
        rs = run.retrieval_summary.set_index("method")
        rs[["p@1", "p@3", "p@5", "p@10"]].plot(kind="bar", ax=axes[0], rot=0)
        axes[0].set_title("Precision@K"); axes[0].set_ylim(0, 1.3)
        rs[["r@1", "r@3", "r@5", "r@10", "mrr"]].plot(kind="bar", ax=axes[1], rot=0)
        axes[1].set_title("Recall@K and MRR"); axes[1].set_ylim(0, 1.3)
        for ax in axes:
            _label_bars(ax)
            ax.legend(fontsize=7, loc="upper center", ncol=5, frameon=False)
        fig.suptitle(stamp + " | retrieval", color="crimson" if run.result_type == "synthetic_smoke_test" else "black", fontsize=11)
        fig.tight_layout()
        p = out_dir / "retrieval.png"
        fig.savefig(p, dpi=140)
        plt.close(fig)
        paths.append(p)
    return paths


def build_markdown(run: EvaluationRun) -> str:
    s = run.summary.copy()
    if not s.empty:
        s["system"] = s["system"].map(lambda x: SYSTEM_LABELS.get(x, x))
    main_cols = ["system", "n_questions", "correctness", "faithfulness", "unsupported_claim_rate", "citation_validity", "citation_precision", "citation_support"]
    abst_cols = ["system", "answer_rate", "abstention_precision", "abstention_recall", "abstention_f1", "false_abstention_rate"]
    ret_cols = ["system", "precision@5", "recall@5", "mrr", "latency_mean_ms", "latency_p50_ms", "latency_p95_ms"]
    lines = [
        f"# Evaluation report: {run.dataset_name}", "", f"> **{run.banner}**", "",
        f"- Result type: `{run.result_type}`", f"- Dataset type: `{run.dataset_type}`; textbook: `{run.textbook}` (doc id `{run.doc_id}`)",
        f"- Embedder: `{run.embedder_name}` (test-only: {run.embedder_test_only})",
        f"- Gemini: `{run.llm_name or 'not used'}`; generators: {run.generators}",
        f"- Systems run: {', '.join(run.modes)}", f"- Started/finished (UTC): {run.started_at} / {run.finished_at}", "",
    ]
    if run.skipped_systems:
        lines += ["## Skipped systems", ""] + [f"- `{k}`: {v}" for k, v in run.skipped_systems.items()] + [""]
    lines += ["## Answer quality", "", df_to_markdown(s[[c for c in main_cols if c in s]]), "",
              "## Abstention (positive class = should abstain)", "", df_to_markdown(s[[c for c in abst_cols if c in s]]), "",
              "## Retrieval metrics and latency per system", "", df_to_markdown(s[[c for c in ret_cols if c in s]]), "",
              "## Retrieval-only comparison (dense vs BM25 vs hybrid RRF)", "", df_to_markdown(run.retrieval_summary), "",
              "## Settings", "", "```json", json.dumps(run.settings_snapshot, indent=2, default=str), "```", "",
              "## Limitations", ""] + [f"- {x}" for x in run.limitations]
    if run.dataset_warnings:
        lines += ["", "## Dataset warnings", ""] + [f"- {w}" for w in run.dataset_warnings[:20]]
    return "\n".join(lines) + "\n"


def save_run(run: EvaluationRun, out_dir: Path | str) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    run.per_question.to_csv(out / "per_question.csv", index=False, encoding="utf-8")
    run.summary.to_csv(out / "summary.csv", index=False, encoding="utf-8")
    run.summary_by_language.to_csv(out / "summary_by_language.csv", index=False, encoding="utf-8")
    run.retrieval_per_question.to_csv(out / "retrieval_per_question.csv", index=False, encoding="utf-8")
    run.retrieval_summary.to_csv(out / "retrieval_summary.csv", index=False, encoding="utf-8")
    meta = {k: getattr(run, k) for k in ("dataset_name", "dataset_type", "textbook", "doc_id", "embedder_name", "embedder_test_only", "llm_name",
                                         "generators", "modes", "started_at", "finished_at", "result_type", "banner", "limitations",
                                         "skipped_systems", "settings_snapshot", "dataset_warnings")}
    meta["summary"] = json.loads(run.summary.to_json(orient="records"))
    meta["retrieval_summary"] = json.loads(run.retrieval_summary.to_json(orient="records"))
    (out / "summary.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (out / "README_RESULTS.md").write_text(f"**{run.banner}**\n\nSee report.md for the full report.\n", encoding="utf-8")
    save_charts(run, out)
    (out / "report.md").write_text(build_markdown(run), encoding="utf-8")
    return out
