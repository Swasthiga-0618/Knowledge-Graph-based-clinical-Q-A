"""Print what the KG retriever sends for a fixed set of questions (no LLM calls).

    python eval/retrieval_probe.py            # summary
    python eval/retrieval_probe.py --json out.json
"""
import json
import sys
from collections import Counter

from kgqa.config import settings
from kgqa.qa import _kg_retriever
from kgqa.retrieval import fact_text

QUESTIONS = [
    "When should a child with diarrhoea be referred to hospital?",
    "What is the first-line inhaler treatment for moderate COPD?",
    "Which conditions are treated with ceftriaxone, and at what dose?",
    "What are the warning signs in dengue?",
    "What are the danger signs in a febrile child?",
    "What investigations are recommended for severe acute malnutrition?",
    "When should a lumbar puncture not be done in acute encephalitis syndrome?",
    "Which drugs should be avoided for fever in dengue?",
    "How is septic shock in children managed?",
    "What is the treatment for typhoid fever?",
    "What is the insulin dose for type 1 diabetes?",
]


def main():
    r = _kg_retriever(None)
    out = {}
    for q in QUESTIONS:
        c = r.retrieve(q, max_facts=settings.max_facts)
        docs = Counter(f["file"].split("_", 1)[1][:24] for f in c.facts)
        out[q] = {"linked": [n["name"] for n in c.linked], "n_facts": len(c.facts), "docs": dict(docs),
                  "facts": [fact_text(f) for f in c.facts], "chunks": [x["file"] for x in c.chunks],
                  "unknown_terms": getattr(c, "unknown_terms", [])}
        print(f"{len(c.facts):>3} facts | {len(docs)} docs | {q[:60]:<60} | linked={out[q]['linked']}"
              + (f" | unknown={out[q]['unknown_terms']}" if out[q]["unknown_terms"] else ""))
    if "--json" in sys.argv:
        json.dump(out, open(sys.argv[sys.argv.index("--json") + 1], "w", encoding="utf-8"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
