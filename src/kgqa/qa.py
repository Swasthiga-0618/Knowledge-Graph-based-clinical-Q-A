"""Step 5: grounded answer generation -- structured clinical format with numbered citations."""
from __future__ import annotations

import hashlib
import json
import re
import threading
from dataclasses import dataclass
from functools import lru_cache

from pydantic import BaseModel, Field

from .config import PROCESSED_DIR, ROOT, settings
from .graph import get_store, load_graph_json
from .ingest import load_chunks, load_documents
from .llm import parse
from .retrieval import BaselineRetriever, ChunkIndex, Context, KGRetriever

DISCLAIMER = ("Independent demo built on publicly available ICMR Standard Treatment Workflows; not affiliated "
              "with or endorsed by ICMR. For education only -- not medical advice. Always verify against the "
              "official STW and use clinical judgement.")

PROMPT_VERSION = "v2-structured"  # bump when SYSTEM / schema change, to invalidate the answer cache

SYSTEM = """You answer clinical questions using ONLY the provided context, which comes from \
Indian Council of Medical Research (ICMR) Standard Treatment Workflows (STWs).

Fill the structured fields:
- summary: 1-3 sentences that directly answer the question.
- treatment: one row per drug/intervention recommendation. Copy dose, route, frequency, \
duration and patient group EXACTLY as written; put the branch condition / indication in \
`when` (e.g. "severe dehydration", "if no improvement in 48 h"). Use "" for anything not stated.
- referral, red_flags, investigations: short items, one criterion each.
- other: any other point needed to answer the question.
Only fill sections relevant to the question; leave the rest empty.

Rules:
- Use only facts in the context. Never add drugs, doses or advice from general knowledge.
- Every item lists the context ids it is based on in `refs` (e.g. ["F3", "C1"]).
- If the context does not contain the answer, set answerable=false, explain briefly in \
summary that the provided STWs do not cover it, and leave all lists empty. Do not guess."""


class Item(BaseModel):
    text: str
    refs: list[str] = Field(description="Context ids supporting this item, e.g. ['F3']")


class DoseRow(BaseModel):
    drug: str = Field(description="Drug or intervention (generic name)")
    dose: str
    route: str
    frequency: str
    duration: str
    patient_group: str
    when: str = Field(description="Indication / flowchart branch / condition for this row")
    refs: list[str]


class ClinicalAnswer(BaseModel):
    answerable: bool = Field(description="False if the context does not contain the answer")
    summary: str
    summary_refs: list[str]
    treatment: list[DoseRow]
    referral: list[Item]
    red_flags: list[Item]
    investigations: list[Item]
    other: list[Item]


@dataclass
class QAResult:
    question: str
    answer: str                    # rendered markdown (also what the evaluation judge sees)
    answerable: bool
    citations: list[dict]          # numbered sources: {n, ref, file, title, page, evidence}
    context: Context
    mode: str
    structured: ClinicalAnswer | None = None
    cached: bool = False
    model: str | None = None
    cache_key: str | None = None


# ------------------------------------------------------------------ citations
SPECIALTIES = {"paediatrics", "pulmonology", "psychiatry", "neurology", "ent", "dermatology",
               "gastroenterology", "nephrology", "urology", "oncology", "ophthalmology", "orthopaedics"}


@lru_cache(maxsize=1)
def _documents_by_file() -> dict[str, dict]:
    docs = load_documents()
    if not docs:  # fresh clone without documents.json: use the copy stored in graph.json
        try:
            docs = load_graph_json().get("documents", {})
        except SystemExit:
            docs = {}
    return {d["file"]: d for d in docs.values() if d.get("file")}


def doc_title(file: str | None) -> str:
    """'1725952338_paediatrics_diarrhea.pdf' -> 'Diarrhea STW (Paediatrics)', plus ICD-10 when known."""
    if not file:
        return "STW"
    meta = _documents_by_file().get(file)
    if meta and meta.get("title"):
        icd = f", ICD-10 {'/'.join(meta['icd10'])}" if meta.get("icd10") else ""
        spec = meta.get("specialty")
        return f"{meta['title']} STW" + (f" ({spec}{icd})" if spec or icd else "").replace("(, ", "(")
    stem = re.sub(r"^\d+_(\d+_)?", "", file.rsplit(".", 1)[0])
    parts = [p for p in stem.split("_") if p]
    spec = parts.pop(0) if parts and parts[0].lower() in SPECIALTIES and len(parts) > 1 else None
    name = " ".join(parts).replace("  ", " ").strip().title() or stem
    return f"{name} STW" + (f" ({spec.title()})" if spec else "")


def _number_refs(ans: ClinicalAnswer, ctx: Context) -> tuple[dict, list[dict]]:
    """Assign [1], [2], ... to context ids in order of first use."""
    srcs = ctx.sources()
    order: list[str] = []
    groups = [ans.summary_refs] + [r.refs for r in ans.treatment] + \
             [i.refs for sec in (ans.referral, ans.red_flags, ans.investigations, ans.other) for i in sec]
    for refs in groups:
        for r in refs:
            if r in srcs and r not in order:
                order.append(r)
    # Facts quoting the same line of the same page share one citation number.
    num, first, keep = {}, {}, []
    for r in order:
        key = (srcs[r]["file"], srcs[r]["page"], (srcs[r].get("evidence") or "").strip().lower())
        if key not in first:
            first[key] = len(keep) + 1
            keep.append(r)
        num[r] = first[key]
    order = keep
    docs = _documents_by_file()

    def url(file, page):
        u = (docs.get(file) or {}).get("source_url")
        return f"{u}#page={page}" if u and page else u

    cites = [{"n": num[r], "ref": r, "file": srcs[r]["file"], "title": doc_title(srcs[r]["file"]),
              "page": srcs[r]["page"], "evidence": (srcs[r].get("evidence") or "").strip(),
              "evidence_status": srcs[r].get("evidence_status"), "url": url(srcs[r]["file"], srcs[r]["page"])}
             for r in order]
    return num, cites


def _cite(refs: list[str], num: dict) -> str:
    ns = sorted({num[r] for r in refs if r in num})
    return " " + "".join(f"[{n}]" for n in ns) if ns else ""


def render_markdown(ans: ClinicalAnswer, num: dict) -> str:
    out = [ans.summary + _cite(ans.summary_refs, num)]
    if ans.treatment:
        out.append("\n**Treatment**\n")
        out.append("| Drug | Dose | Route | Frequency | Duration | Patient group | When | Src |")
        out.append("|---|---|---|---|---|---|---|---|")
        for r in ans.treatment:
            cells = [r.drug, r.dose, r.route, r.frequency, r.duration, r.patient_group, r.when, _cite(r.refs, num).strip()]
            out.append("| " + " | ".join((c or "–").replace("|", "/") for c in cells) + " |")
    for title, items in (("Referral criteria", ans.referral), ("Red flags", ans.red_flags),
                         ("Investigations", ans.investigations), ("Other", ans.other)):
        if items:
            out.append(f"\n**{title}**")
            out += [f"- {i.text}{_cite(i.refs, num)}" for i in items]
    return "\n".join(out)


def render_sources(cites: list[dict]) -> str:
    lines = []
    for c in cites:
        ev = c["evidence"].replace("\n", " ")
        ev = (ev[:180] + "…") if len(ev) > 180 else ev
        flag = " (quote only partly matched in PDF)" if c.get("evidence_status") == "partial" else ""
        lines.append(f"[{c['n']}] {c['title']}, p.{c['page']}" + (f' -- "{ev}"' if ev else "") + flag)
    return "\n".join(lines)


# ---------------------------------------------------------------- answer cache
_CACHE_FILE = PROCESSED_DIR / "answer_cache.json"
# Pre-answered example questions, committed to git so a fresh deployment answers them instantly
# without using API quota. Rebuild with `python scripts/build_demo_cache.py` after a graph rebuild.
DEMO_CACHE_FILE = ROOT / "data" / "demo_answers.json"
_cache_lock = threading.Lock()
_cache: dict | None = None
_demo: dict | None = None


def _cache_get(key: str) -> dict | None:
    global _cache, _demo
    with _cache_lock:
        if _cache is None:
            _cache = json.loads(_CACHE_FILE.read_text(encoding="utf-8")) if _CACHE_FILE.exists() else {}
        if _demo is None:
            _demo = json.loads(DEMO_CACHE_FILE.read_text(encoding="utf-8")) if DEMO_CACHE_FILE.exists() else {}
        return _cache.get(key) or _demo.get(key)


def _cache_put(key: str, value: dict) -> None:
    with _cache_lock:
        _cache[key] = value
        _CACHE_FILE.write_text(json.dumps(_cache, ensure_ascii=False), encoding="utf-8")


# ---------------------------------------------------------------------- answer
def _prompt(question: str, ctx: Context) -> str:
    return f"CONTEXT:\n{ctx.render()}\n\nQUESTION: {question}"


def _cache_key(question: str, ctx: Context) -> str:
    # Key covers the prompt text (so a rebuilt graph or new PDFs change it), the
    # instructions/schema version, and the answer provider/models.
    return hashlib.sha256("\x1f".join([PROMPT_VERSION, SYSTEM, settings.answer_provider,
                                       ",".join(settings.answer_models), _prompt(question, ctx)]).encode()).hexdigest()


def _retrieve(question: str, mode: str = "kg", backend: str | None = None) -> Context:
    if mode == "baseline":
        return BaselineRetriever(_chunk_index()).retrieve(question)
    return _kg_retriever(backend).retrieve(question, max_facts=settings.max_facts,
                                           n_chunks=settings.supporting_passages)


def is_cached(question: str, mode: str = "kg") -> bool:
    """True if this question would be answered from the cache (no API call)."""
    return _cache_get(_cache_key(question, _retrieve(question, mode))) is not None


def answer(question: str, ctx: Context, mode: str) -> QAResult:
    from . import llm

    prompt = _prompt(question, ctx)
    key = _cache_key(question, ctx)
    hit = _cache_get(key)
    if hit:
        out, model, cached = ClinicalAnswer.model_validate(hit["answer"]), hit.get("model"), True
    else:
        out = parse(system=SYSTEM, content=prompt, output=ClinicalAnswer, effort=settings.answer_effort,
                    max_tokens=8000, model=settings.answer_models, provider=settings.answer_provider)
        model, cached = llm.last_model_used(), False
        _cache_put(key, {"answer": out.model_dump(), "model": model, "question": question, "mode": mode})
    num, cites = _number_refs(out, ctx)
    return QAResult(question, render_markdown(out, num), out.answerable, cites, ctx, mode,
                    structured=out, cached=cached, model=model, cache_key=key)


@lru_cache(maxsize=1)
def _chunk_index() -> ChunkIndex:
    return ChunkIndex(load_chunks())


@lru_cache(maxsize=2)
def _kg_retriever(backend: str | None = None) -> KGRetriever:
    store = get_store(backend)
    g = load_graph_json()
    if (backend or settings.graph_backend) != "neo4j":
        store.load(g)  # in-memory backend: load from graph.json
    return KGRetriever(store, _chunk_index(), edges=g["edges"])


def ask(question: str, mode: str = "kg", backend: str | None = None) -> QAResult:
    """Answer from the knowledge graph. mode="baseline" (plain text search, no graph) exists
    only so the evaluation can compare against it; the app and CLI always use the graph."""
    return answer(question, _retrieve(question, mode, backend), mode)
