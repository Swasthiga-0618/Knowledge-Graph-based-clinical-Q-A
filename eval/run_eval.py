"""Evaluate the knowledge-graph Q&A on a question set.

Optionally compare with a plain text-search baseline (no graph): --modes kg,baseline

Usage:
    python eval/run_eval.py --questions eval/questions.jsonl [--limit 20]

questions.jsonl, one per line:
    {"id": "q1", "question": "...", "reference_answer": "...", "source_file": "dengue.pdf",
     "answerable": true}

Writes eval/results/<timestamp>/results.jsonl and summary.json.
Metrics per answer (LLM judge + automatic):
    correctness   0/1/2   vs reference answer
    faithfulness  0/1/2   every claim supported by the retrieved context (hallucination check)
    cited         bool    at least one citation returned
    source_hit    bool    a citation points to the expected source file
    abstain_ok    bool    for unanswerable questions, the system said it can't answer
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kgqa.config import settings  # noqa: E402
from kgqa.llm import parse  # noqa: E402
from kgqa.qa import ask  # noqa: E402

JUDGE_SYSTEM = """You grade answers from a clinical Q&A system built on ICMR Standard Treatment Workflows.
Be strict about drugs, doses, durations, patient groups and care levels: a wrong dose is incorrect.

correctness (compare to REFERENCE ANSWER):
  2 = all key facts match the reference, nothing clinically wrong
  1 = partially correct or missing important qualifiers
  0 = wrong, contradicts the reference, or fails to answer
faithfulness (compare to RETRIEVED CONTEXT only):
  2 = every clinical claim is supported by the context
  1 = minor unsupported details
  0 = contains clinical claims not in the context (hallucination)"""


class Grade(BaseModel):
    correctness: int = Field(description="0, 1 or 2")
    faithfulness: int = Field(description="0, 1 or 2")
    rationale: str


def judge(q: dict, answer: str, context: str) -> Grade:
    prompt = (f"QUESTION: {q['question']}\n\nREFERENCE ANSWER: {q.get('reference_answer', '')}\n\n"
              f"RETRIEVED CONTEXT:\n{context}\n\nSYSTEM ANSWER:\n{answer}")
    return parse(system=JUDGE_SYSTEM, content=prompt, output=Grade, effort=settings.judge_effort, max_tokens=4000,
                 model=settings.answer_models, provider=settings.answer_provider)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default="eval/questions.jsonl")
    ap.add_argument("--modes", default="kg", help="kg, or kg,baseline to compare")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    qs = [json.loads(l) for l in Path(args.questions).read_text(encoding="utf-8").splitlines() if l.strip()]
    qs = [q for q in qs if not q.get("needs_review")][: args.limit]
    if not qs:
        raise SystemExit("No reviewed questions found (remove needs_review after checking each one).")

    out_dir = Path("eval/results") / time.strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    with (out_dir / "results.jsonl").open("w", encoding="utf-8") as f:
        for q in qs:
            for mode in args.modes.split(","):
                r = ask(q["question"], mode=mode)
                g = judge(q, r.answer, r.context.render())
                expected_answerable = q.get("answerable", True)
                row = {
                    "id": q["id"], "mode": mode, "question": q["question"], "answer": r.answer,
                    "correctness": g.correctness, "faithfulness": g.faithfulness, "rationale": g.rationale,
                    "cited": bool(r.citations),
                    "source_hit": bool(q.get("source_file")) and any(c.get("file") == q["source_file"] for c in r.citations),
                    "abstain_ok": None if expected_answerable else (not r.answerable),
                    "n_facts": len(r.context.facts), "n_chunks": len(r.context.chunks),
                }
                rows.append(row)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(f"{q['id']:>6} {mode:<8} correct={g.correctness} faithful={g.faithfulness} cited={row['cited']}")

    summary = {}
    for mode in args.modes.split(","):
        rs = [r for r in rows if r["mode"] == mode]
        unans = [r for r in rs if r["abstain_ok"] is not None]
        summary[mode] = {
            "n": len(rs),
            "correctness_mean": round(statistics.mean(r["correctness"] for r in rs) / 2, 3),
            "fully_correct_rate": round(sum(r["correctness"] == 2 for r in rs) / len(rs), 3),
            "faithfulness_mean": round(statistics.mean(r["faithfulness"] for r in rs) / 2, 3),
            "hallucination_rate": round(sum(r["faithfulness"] == 0 for r in rs) / len(rs), 3),
            "citation_rate": round(sum(r["cited"] for r in rs) / len(rs), 3),
            "source_hit_rate": round(sum(r["source_hit"] for r in rs) / len(rs), 3),
            "abstain_accuracy": round(sum(r["abstain_ok"] for r in unans) / len(unans), 3) if unans else None,
        }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
