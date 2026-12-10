"""Command line: python -m kgqa <command>

  ingest            index PDFs in data/raw and split into text chunks
  extract           LLM extracts entities/relations from each PDF (cached per PDF)
  update            add new PDFs in one go: ingest + extract only new PDFs + build
  build             merge extractions into data/processed/graph.json (+ load Neo4j if selected)
  stats             print graph statistics
  ask "question"    answer a question from the knowledge graph (--show-context)
"""
from __future__ import annotations

import argparse
import json
import sys

from .config import settings


def main() -> None:
    # Windows consoles default to cp1252 and crash on characters like "≥" or "µ".
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(prog="kgqa")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ingest")
    e = sub.add_parser("extract")
    e.add_argument("--force", action="store_true", help="re-extract even if cached")
    e.add_argument("--limit", type=int, help="only the first N PDFs (for a cheap trial run)")
    e.add_argument("--only", nargs="+", metavar="NAME",
                   help="only PDFs whose file name contains one of these (combine with --force to redo)")
    sub.add_parser("build")
    sub.add_parser("update", help="ingest + extract new PDFs + build")
    sub.add_parser("stats")
    a = sub.add_parser("ask")
    a.add_argument("question")
    a.add_argument("--show-context", action="store_true")
    args = p.parse_args()

    if args.cmd == "ingest":
        from .ingest import ingest
        n_docs, n_chunks = ingest()
        print(f"Indexed {n_docs} PDFs into {n_chunks} chunks.")

    elif args.cmd == "extract":
        from .extract import extract_all
        extract_all(force=args.force, limit=args.limit, only=args.only)

    elif args.cmd == "build":
        _build()

    elif args.cmd == "update":
        from .extract import extract_all
        from .ingest import ingest
        n_docs, n_chunks = ingest()
        print(f"Indexed {n_docs} PDFs into {n_chunks} chunks.")
        extract_all()  # cached PDFs are skipped, so only new ones call the LLM
        _build()
        print("Done. Restart the Streamlit app to load the new graph.")

    elif args.cmd == "stats":
        from .graph import load_graph_json, stats
        print(json.dumps(stats(load_graph_json()), indent=2))

    elif args.cmd == "ask":
        import time
        from .qa import DISCLAIMER, ask, render_sources
        t = time.perf_counter()
        r = ask(args.question)
        took = time.perf_counter() - t
        if args.show_context:
            print("Linked nodes:", [n["name"] for n in r.context.linked])
            print(r.context.render(), "\n" + "-" * 60)
        print(r.answer)
        if r.citations:
            print("\nSources:\n" + render_sources(r.citations))
        print(f"\n({'cached' if r.cached else r.model}, {took:.1f}s)  {DISCLAIMER}")


def _build() -> None:
    from .extract import load_extractions
    import json
    from .config import EVIDENCE_REPORT
    from .graph import build_graph, get_store, save_graph, stats
    from .ingest import load_documents, load_pages
    pages = load_pages()
    if not pages:
        print("No page text found (run `python -m kgqa ingest`) -- evidence will not be verified.")
    g = build_graph(load_extractions(), pages=pages or None, documents=load_documents(),
                    evidence_policy=settings.evidence_policy)
    EVIDENCE_REPORT.write_text(json.dumps(g["evidence_report"], indent=2, ensure_ascii=False), encoding="utf-8")
    save_graph(g)
    if settings.graph_backend == "neo4j":
        get_store("neo4j").load(g)
        print("Loaded into Neo4j.")
    st = stats(g)
    print(f"Graph: {st['nodes']} nodes, {st['edges']} edges from {st['docs']} documents.")
    ev = st["evidence"]
    print(f"Evidence check: {ev.get('verified', 0)} verified, {ev.get('partial', 0)} partial (kept, flagged), "
          f"{st['dropped']} dropped as unsupported, {ev.get('unchecked', 0)} unchecked. "
          f"Details: {EVIDENCE_REPORT.name}")
    changed = [m["file"] for m in g["documents"].values() if m["extraction"]["pdf_changed_since"]]
    if changed:
        print(f"WARNING: these PDFs changed since extraction -- run `python -m kgqa extract`: {changed}")


if __name__ == "__main__":
    main()
