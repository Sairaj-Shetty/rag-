"""DocuMind AI evaluation harness (Phase 2).

Runs the full pipeline (upload -> retrieve -> chat) against the dataset in
``questions.json`` and measures:

- retrieval hit rate   — the expected page appears among the retrieved sources
- top-1 accuracy       — the first retrieved source is the expected page
- citation correctness — the answer cites the expected page
- answer correctness   — all expected keywords appear in the answer
- refusal correctness  — unanswerable questions are refused (no_evidence)

Usage:
    .venv/bin/python evaluation/run_evaluation.py                 # hash + extractive (offline/CI)
    .venv/bin/python evaluation/run_evaluation.py --real-embedding  # real MiniLM if available
    .venv/bin/python evaluation/run_evaluation.py --llm-path models/qwen2.5-3b-instruct-q4_k_m.gguf
    .venv/bin/python evaluation/run_evaluation.py --no-expansion  # A/B the follow-up expansion

Results are printed as a table and saved to evaluation/results.json (git-ignored).
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

DATASET = ROOT / "evaluation" / "questions.json"
CATEGORIES = ["direct", "paraphrased", "informal", "misspelled", "followup", "unanswerable"]


def _category_row(label: str, rows: list[dict]) -> str:
    """One summary row. Each metric uses only the rows where it applies."""
    retrieval = [r for r in rows if r["expected_page"] is not None]
    refusals = [r for r in rows if r["expected_page"] is None]

    def rate(key: str, subset: list[dict]) -> str:
        if not subset:
            return "     n/a"
        return f"{100.0 * sum(1 for r in subset if r[key]) / len(subset):>8.0f}%"

    return (
        f"{label:<14}{len(rows):>4}"
        f"{rate('retrieval_hit', retrieval):>11}"
        f"{rate('top1_hit', retrieval):>8}"
        f"{rate('citation_correct', retrieval):>10}"
        f"{rate('answer_correct', retrieval):>9}"
        f"{rate('refusal_correct', refusals):>9}"
    )


def build_pdf(pages: list[str]) -> bytes:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(50, 50, 545, 750), text, fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


def run_evaluation(real_embedding: bool, llm_path: str | None, expansion: bool) -> dict:
    dataset = json.loads(DATASET.read_text())
    tmp = Path(tempfile.mkdtemp(prefix="documind_eval_"))

    embedding_kwargs: dict = {"embedding_backend": "hash", "embedding_dim": 1024}
    mini_lm = ROOT / "models" / "all-MiniLM-L6-v2"
    if real_embedding and mini_lm.exists():
        embedding_kwargs = {
            "embedding_backend": "sentence_transformers",
            "embedding_model_path": mini_lm,
            "embedding_device": "cpu",
        }

    settings = Settings(
        data_dir=tmp / "data",
        models_dir=tmp / "models",
        chunk_size=500,
        chunk_overlap=80,
        min_chunk_chars=40,
        llm_backend="llama_cpp" if llm_path else "extractive",
        llm_model_path=Path(llm_path) if llm_path else None,
        retrieve_with_history=expansion,
        session_ttl_minutes=0,
        cleanup_orphans_on_startup=False,
        _env_file=None,
        **embedding_kwargs,
    )
    backend_label = f"embedding={settings.embedding_backend}, llm={settings.llm_backend}"

    records: list[dict] = []
    with TestClient(create_app(settings)) as client:
        for document in dataset["documents"]:
            pdf = build_pdf(document["pages"])
            upload = client.post(
                "/api/documents", files={"file": (document["name"], pdf, "application/pdf")}
            )
            assert upload.status_code == 201, upload.text
            session_id = upload.json()["session"]["session_id"]

            for question in document["questions"]:
                response = client.post(
                    f"/api/documents/{session_id}/chat", json={"question": question["text"]}
                )
                assert response.status_code == 200, response.text
                body = response.json()

                expected_page = question["expected_page"]
                source_pages = [s["page_number"] for s in body["sources"]]
                answer_lower = body["answer"].lower()
                keywords_ok = all(
                    keyword.lower() in answer_lower for keyword in question["expected_keywords"]
                )
                is_unanswerable = expected_page is None
                record = {
                    "id": question["id"],
                    "category": question["category"],
                    "question": question["text"],
                    "expected_page": expected_page,
                    # Unanswerable questions measure refusal only; answerable
                    # questions measure retrieval/citation/answer quality.
                    "retrieval_hit": (not is_unanswerable) and expected_page in source_pages,
                    "top1_hit": (not is_unanswerable) and bool(source_pages)
                                and source_pages[0] == expected_page,
                    "citation_correct": (not is_unanswerable)
                                        and expected_page in body["cited_pages"],
                    "answer_correct": (not is_unanswerable) and keywords_ok,
                    "refusal_correct": is_unanswerable and body["status"] == "no_evidence",
                    "status": body["status"],
                    "cited_pages": body["cited_pages"],
                    "max_similarity": body["max_similarity"],
                    "answer": body["answer"][:200],
                }
                records.append(record)

    return {
        "backend": backend_label,
        "retrieve_with_history": expansion,
        "records": records,
    }


def summarise(results: dict) -> str:
    """Build the category table + overall row."""
    lines = [
        f"Backend: {results['backend']}  |  follow-up expansion: {results['retrieve_with_history']}",
        "",
        f"{'category':<14}{'n':>4}{'retrieval':>11}{'top-1':>8}{'citation':>10}{'answer':>9}{'refusal':>9}",
        "-" * 65,
    ]
    for category in CATEGORIES:
        rows = [r for r in results["records"] if r["category"] == category]
        if not rows:
            continue
        lines.append(_category_row(category, rows))
    answerable = [r for r in results["records"] if r["expected_page"] is not None]
    unanswerable = [r for r in results["records"] if r["expected_page"] is None]
    lines.append("-" * 65)
    lines.append(_category_row("OVERALL", answerable + unanswerable))
    failures = [r for r in rows if not (r["refusal_correct"] or r["answer_correct"])]
    if failures:
        lines.append("")
        lines.append("Failed cases:")
        for record in failures:
            lines.append(
                f"  [{record['category']}] {record['id']}: expected page "
                f"{record['expected_page']}, status={record['status']}, "
                f"cited={record['cited_pages']}, sim={record['max_similarity']}"
            )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="DocuMind AI evaluation")
    parser.add_argument("--real-embedding", action="store_true", help="use real MiniLM if available")
    parser.add_argument("--llm-path", type=str, default=None, help="path to a .gguf model for real LLM answers")
    parser.add_argument("--expansion", action="store_true",
                        help="enable follow-up query expansion (production default is OFF — see README)")
    args = parser.parse_args()

    results = run_evaluation(
        real_embedding=args.real_embedding,
        llm_path=args.llm_path,
        expansion=args.expansion,
    )
    report = summarise(results)
    print(report)

    out_path = ROOT / "evaluation" / "results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
