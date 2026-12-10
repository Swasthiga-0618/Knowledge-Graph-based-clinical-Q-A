"""Draft evaluation questions from the STW PDFs with the LLM -- for HUMAN REVIEW.

Every drafted question is written with "needs_review": true. Check each one
against the PDF, fix the reference answer if needed, then delete the
needs_review flag. run_eval.py ignores unreviewed questions.

Usage:
    python eval/draft_questions.py --per-doc 4 [--limit 10]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kgqa.config import RAW_DIR  # noqa: E402
from kgqa.ingest import doc_id_for  # noqa: E402
from kgqa.llm import parse  # noqa: E402

SYSTEM = """You write evaluation questions for a clinical Q&A system over ICMR Standard Treatment \
Workflows. Each question must be answerable ONLY from the given document, with a short, precise \
reference answer copied from it (keep doses, durations, patient groups, care levels exact).
Mix question types: treatment/dose, referral criteria, red flags, investigations, and at least \
one multi-hop question (e.g. treatment for a specific patient group or branch of the flowchart)."""


class QA(BaseModel):
    question: str
    reference_answer: str
    page: int
    kind: Literal["treatment", "referral", "red_flag", "investigation", "symptoms", "multi_hop", "other"]


class QASet(BaseModel):
    items: list[QA]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-doc", type=int, default=4)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", default="eval/questions.jsonl")
    args = ap.parse_args()

    out = Path(args.out)
    n = 0
    with out.open("a", encoding="utf-8") as f:
        for pdf in sorted(RAW_DIR.glob("*.pdf"))[: args.limit]:
            res = parse(system=SYSTEM,
                        content=[pdf, f"Write {args.per_doc} questions."],
                        output=QASet, effort="low", max_tokens=8000)
            for i, qa in enumerate(res.items, 1):
                f.write(json.dumps({
                    "id": f"{doc_id_for(pdf.name)}-{i}", "question": qa.question,
                    "reference_answer": qa.reference_answer, "source_file": pdf.name, "page": qa.page,
                    "kind": qa.kind, "answerable": True, "needs_review": True,
                }, ensure_ascii=False) + "\n")
                n += 1
            print(f"{pdf.name}: {len(res.items)} questions")
    print(f"Appended {n} draft questions to {out}. Review them before running the eval.")


if __name__ == "__main__":
    main()
