"""Pre-answer the app's example questions into data/demo_answers.json (committed to git).

A deployed app then answers the examples instantly, without using API quota.
Run it again after every graph rebuild (the cached answers are tied to the graph facts):

    python scripts/build_demo_cache.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kgqa import qa  # noqa: E402
from kgqa.examples import ALL_EXAMPLES  # noqa: E402


def main() -> None:
    demo = {}
    for i, q in enumerate(ALL_EXAMPLES, 1):
        r = qa.ask(q)
        hit = qa._cache_get(r.cache_key)
        demo[r.cache_key] = {**hit, "question": q}
        print(f"[{i}/{len(ALL_EXAMPLES)}] {'cached' if r.cached else r.model:<24} {q}")
    qa.DEMO_CACHE_FILE.write_text(json.dumps(demo, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(demo)} answers to {qa.DEMO_CACHE_FILE.relative_to(qa.ROOT)}")


if __name__ == "__main__":
    main()
