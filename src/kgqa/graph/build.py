"""Step 3: merge per-document extractions into one normalised graph.

Output is a backend-neutral {"nodes": [...], "edges": [...]} dict saved to
data/processed/graph.json, then loaded into NetworkX or Neo4j.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict

from ..config import GRAPH_FILE

QUALIFIERS = ("line_of_treatment", "dose", "route", "frequency", "duration",
              "care_level", "patient_group", "condition_note")


def norm(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"\(.*?\)", "", s)            # drop parentheticals: "ORS (oral rehydration)"
    # Combination drugs: "A and B", "A / B", "A + B", "A & B" -> one canonical form.
    s = re.sub(r"\s*(?:\band\b|/|\+|&)\s*", " + ", s)
    s = re.sub(r"[^a-z0-9+ ]+", " ", s)
    s = s.replace("ae", "e").replace("oe", "e")  # diarrhoea/diarrhea, anaemia/anemia -> one node
    return re.sub(r"\s+", " ", s).strip()


def node_id(etype: str, name: str) -> str:
    return f"{etype}:{norm(name)}"


def build_graph(extractions: list[dict], pages: dict | None = None, documents: dict | None = None,
                evidence_policy: str = "drop") -> dict:
    """Merge extractions into one graph.

    pages     (doc_id, page) -> text; when given, every relation's evidence is checked
              against the PDF text (see kgqa.verify) and unverified facts are dropped
              (evidence_policy="drop") or kept with a flag ("keep").
    documents doc_id -> metadata from ingest (title, ICD-10, URL, hash...), stored in the
              graph together with each document's extraction details.
    """
    from ..verify import check, doc_texts

    texts = doc_texts(pages) if pages else {}
    report: dict[str, dict] = {}
    # Pass 1: alias table across all documents (alias -> canonical display name).
    alias_to_name: dict[str, str] = {}
    for ex in extractions:
        for e in ex["entities"]:
            alias_to_name.setdefault(norm(e["name"]), e["name"])
            for a in e.get("aliases", []):
                alias_to_name.setdefault(norm(a), e["name"])

    nodes: dict[str, dict] = {}
    edges: list[dict] = []
    for ex in extractions:
        doc, file = ex["doc_id"], ex.get("file", ex["doc_id"])
        local: dict[str, str] = {}  # entity name in this doc -> node id
        for e in ex["entities"]:
            canon = alias_to_name.get(norm(e["name"]), e["name"])
            nid = node_id(e["type"], canon)
            n = nodes.setdefault(nid, {"id": nid, "name": canon, "type": e["type"],
                                       "aliases": set(), "docs": set()})
            n["aliases"].update(a for a in e.get("aliases", []) + [e["name"]] if a != canon)
            n["docs"].add(doc)
            local[norm(e["name"])] = nid
            for a in e.get("aliases", []):
                local.setdefault(norm(a), nid)

        rep = report.setdefault(doc, {"file": file, "verified": 0, "partial": 0, "unverified": 0,
                                      "unchecked": 0, "dangling": 0, "dropped": [], "flagged": []})
        for r in ex["relations"]:
            s, t = local.get(norm(r["source"])), local.get(norm(r["target"]))
            if not s or not t:
                rep["dangling"] += 1
                continue  # dangling reference -- extractor named an unlisted entity
            v = check(r, texts.get(doc)) if pages else {"status": "unchecked", "score": None,
                                                         "missing_numbers": [], "found_page": None}
            rep[v["status"]] += 1
            if v["status"] in ("unverified", "partial"):
                item = {"fact": f"{r['source']} -{r['relation']}-> {r['target']}", "evidence": r.get("evidence"),
                        "score": v["score"], "missing_numbers": v["missing_numbers"]}
                if v["status"] == "unverified" and evidence_policy == "drop":
                    rep["dropped"].append(item)
                    continue
                rep["flagged"].append(item)
            page = r.get("page")
            if v["found_page"] and v["found_page"] != page:
                page = v["found_page"]  # quote was found on a different page: trust the PDF
            edges.append({
                "source": s, "target": t, "relation": r["relation"],
                **{q: r.get(q) for q in QUALIFIERS},
                "doc_id": doc, "file": file, "page": page, "evidence": r.get("evidence", ""),
                "evidence_status": v["status"], "evidence_score": v["score"],
            })

    # Deduplicate identical edges (same endpoints, relation, qualifiers, doc).
    seen, unique = set(), []
    for e in edges:
        key = (e["source"], e["target"], e["relation"], e["doc_id"], *(e[q] for q in QUALIFIERS))
        if key not in seen:
            seen.add(key)
            unique.append(e)

    out_nodes = [{**n, "aliases": sorted(n["aliases"]), "docs": sorted(n["docs"])} for n in nodes.values()]
    docs_meta = {}
    for ex in extractions:
        meta = dict((documents or {}).get(ex["doc_id"], {"doc_id": ex["doc_id"], "file": ex.get("file")}))
        meta["extraction"] = {k: ex.get(k) for k in ("model", "prompt_version", "extracted_at", "sha256")}
        meta["extraction"]["pdf_changed_since"] = bool(meta.get("sha256") and ex.get("sha256")
                                                       and meta["sha256"] != ex["sha256"])
        meta["extraction"]["entities"], meta["extraction"]["relations"] = len(ex["entities"]), len(ex["relations"])
        docs_meta[ex["doc_id"]] = meta
    return {"nodes": out_nodes, "edges": unique, "documents": docs_meta, "evidence_report": report}


def save_graph(g: dict) -> None:
    GRAPH_FILE.parent.mkdir(parents=True, exist_ok=True)
    GRAPH_FILE.write_text(json.dumps(g, indent=1, ensure_ascii=False), encoding="utf-8")


def load_graph_json() -> dict:
    if not GRAPH_FILE.exists():
        raise SystemExit(f"{GRAPH_FILE} not found -- run `python -m kgqa build` first.")
    return json.loads(GRAPH_FILE.read_text(encoding="utf-8"))


def stats(g: dict) -> dict:
    return {
        "nodes": len(g["nodes"]),
        "edges": len(g["edges"]),
        "node_types": dict(Counter(n["type"] for n in g["nodes"])),
        "relation_types": dict(Counter(e["relation"] for e in g["edges"])),
        "docs": len({d for n in g["nodes"] for d in n["docs"]}),
        "evidence": dict(Counter(e.get("evidence_status", "unchecked") for e in g["edges"])),
        "dropped": sum(len(r["dropped"]) for r in g.get("evidence_report", {}).values()),
    }
