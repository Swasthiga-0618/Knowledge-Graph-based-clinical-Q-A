"""Streamlit UI:  streamlit run app/streamlit_app.py"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kgqa import qa  # noqa: E402
from kgqa.config import GRAPH_FILE, PROCESSED_DIR  # noqa: E402
from kgqa.examples import EXAMPLES  # noqa: E402
from kgqa.graph import load_graph_json, stats  # noqa: E402
from kgqa.ingest import load_documents  # noqa: E402
from kgqa.llm import LLMRefusal, QuotaExhausted  # noqa: E402
from kgqa.qa import DISCLAIMER, ask, render_sources  # noqa: E402
from kgqa.retrieval import fact_text  # noqa: E402

FEEDBACK_FILE = PROCESSED_DIR / "feedback.jsonl"
# Public demo: max new (non-cached) questions per visitor session, to protect the free API quota.
# 0 = unlimited (default for local use). Set KGQA_SESSION_LIMIT in the deployment's secrets.
SESSION_LIMIT = int(os.getenv("KGQA_SESSION_LIMIT", "0") or 0)

TYPE_COLOURS = {"Condition": "#dbeafe", "Drug": "#dcfce7", "RedFlag": "#fee2e2", "Symptom": "#fef9c3",
                "Sign": "#fef9c3", "Investigation": "#ede9fe", "CareLevel": "#ffedd5", "Procedure": "#e0f2fe",
                "Advice": "#f1f5f9", "Complication": "#fce7f3", "RiskFactor": "#f5f5f4", "PatientGroup": "#ecfccb"}

st.set_page_config(page_title="ICMR STW Clinical Q&A", page_icon="🩺", layout="wide")


# ------------------------------------------------------------------ data refresh
def refresh_if_rebuilt() -> None:
    """After `python -m kgqa build` the graph file changes: reload it without restarting the app."""
    mtime = GRAPH_FILE.stat().st_mtime if GRAPH_FILE.exists() else 0
    if st.session_state.get("graph_mtime") not in (None, mtime):
        qa._kg_retriever.cache_clear()
        qa._chunk_index.cache_clear()
        qa._documents_by_file.cache_clear()
        st.toast("Knowledge graph was rebuilt -- loaded the new version.", icon="🔄")
    st.session_state.graph_mtime = mtime


@st.cache_data(show_spinner=False)
def knowledge_base(graph_mtime: float) -> tuple[dict, dict, dict]:
    g = load_graph_json()
    return stats(g), g.get("documents", {}), load_documents()


# --------------------------------------------------------------------- answering
def run_question(question: str) -> dict:
    if SESSION_LIMIT and st.session_state.new_questions >= SESSION_LIMIT and not qa.is_cached(question):
        return {"question": question, "result": "limit", "took": 0.0}
    t = time.perf_counter()
    with st.status("Searching the knowledge graph and writing the answer…", expanded=False) as status:
        try:
            res = ask(question)
            status.update(label="Done", state="complete")
        except Exception as e:  # shown by render_outcome()
            res = e
            status.update(label="Something went wrong", state="error")
    if not isinstance(res, Exception) and not res.cached:
        st.session_state.new_questions += 1
    return {"question": question, "result": res, "took": time.perf_counter() - t}


# ---------------------------------------------------------------------- display
def graph_dot(result) -> str | None:
    """Graphviz picture of the facts the answer cites (or the top retrieved facts)."""
    cited = {c["ref"] for c in result.citations}
    facts = [f for f in result.context.facts if f["ref"] in cited] or result.context.facts[:12]
    if not facts:
        return None
    esc = lambda s: str(s).replace('"', "'")  # noqa: E731
    lines = ['digraph G { rankdir=LR; bgcolor="transparent"; node [shape=box, style="rounded,filled", '
             'fontname="Helvetica", fontsize=11]; '
             'edge [fontname="Helvetica", fontsize=9, color="#64748b", fontcolor="#94a3b8"];']
    nodes = {}
    for f in facts:
        nodes[f["source"]] = (f["source_name"], f["source_type"])
        nodes[f["target"]] = (f["target_name"], f["target_type"])
    for nid, (name, typ) in nodes.items():
        lines.append(f'"{esc(nid)}" [label="{esc(name)}\\n({typ})", fillcolor="{TYPE_COLOURS.get(typ, "#f1f5f9")}"];')
    for f in facts:
        detail = f.get("dose") or f.get("condition_note") or ""
        detail = (detail[:28] + "…") if len(detail) > 28 else detail
        label = f["relation"].replace("_", " ").lower() + (f"\\n{esc(detail)}" if detail else "")
        lines.append(f'"{esc(f["source"])}" -> "{esc(f["target"])}" [label="{label}"];')
    return "\n".join(lines) + "}"


def answer_markdown(result) -> str:
    out = [f"# {result.question}", "", result.answer]
    if result.citations:
        out += ["", "## Sources", render_sources(result.citations)]
    return "\n".join(out + ["", f"_{DISCLAIMER}_"])


def save_feedback(key: str, item: dict) -> None:
    rating = st.session_state.get(key)
    if rating is None:
        return
    res = item["result"]
    FEEDBACK_FILE.parent.mkdir(parents=True, exist_ok=True)
    with FEEDBACK_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                            "question": item["question"], "helpful": bool(rating),
                            "answer": res.answer, "model": res.model}, ensure_ascii=False) + "\n")
    st.toast("Thanks -- feedback saved.", icon="👍" if rating else "📝")


def show_sources(result) -> None:
    if not result.citations:
        st.caption("No sources cited.")
    for c in result.citations:
        badge = {"verified": "✅ quote verified in PDF", "partial": "⚠️ quote partly matched"}.get(
            c.get("evidence_status"), "")
        link = f" · [open PDF ↗]({c['url']})" if c.get("url") else ""
        ev = c["evidence"].replace("\n", " ")
        ev = (ev[:260] + "…") if len(ev) > 260 else ev
        st.markdown(f"**[{c['n']}] {c['title']}**, page {c['page']}  \n<small>{badge}{link}</small>",
                    unsafe_allow_html=True)
        if ev:
            st.markdown(f"> {ev}")


def show_graph(result, dot: str | None) -> None:
    if dot:
        st.caption("Knowledge-graph facts this answer is based on.")
        st.graphviz_chart(dot, width="stretch")
    ctx = result.context
    with st.expander(f"All retrieved facts ({len(ctx.facts)})"):
        if ctx.linked:
            st.caption("Matched in the graph: " + ", ".join(f"{n['name']} ({n['type']})" for n in ctx.linked))
        if ctx.unknown_terms:
            st.caption(f"Not found in any STW: {', '.join(ctx.unknown_terms)}")
        for f in ctx.facts:
            st.text(f"[{f['ref']}] {fact_text(f)}")
        if not ctx.facts:
            st.caption("No matching facts in the knowledge graph.")


def show_result(result, took: float, key: str, item: dict) -> None:
    if not result.answerable:
        st.warning("**Not covered by the loaded STWs.** See *Covered conditions* in the sidebar.", icon="📭")
    st.markdown(result.answer)
    n_docs = len({c["file"] for c in result.citations})
    meta = [f"{len(result.citations)} source{'s' * (len(result.citations) != 1)}"
            + (f" from {n_docs} STW{'s' * (n_docs != 1)}" if n_docs else ""),
            "⚡ cached" if result.cached else f"{took:.1f}s"]
    st.caption(" · ".join(meta))

    if result.citations or result.context.facts:
        dot = graph_dot(result)
        sources, graph = st.tabs([f"📚 Sources ({len(result.citations)})", "🕸️ Knowledge graph"])
        with sources:
            show_sources(result)
        with graph:
            show_graph(result, dot)

    left, right = st.columns([1, 4])
    with left:
        st.feedback("thumbs", key=key, on_change=save_feedback, args=(key, item))
    with right:
        st.download_button("⬇️ Download", answer_markdown(result), key=f"dl-{key}",
                           file_name="stw_answer.md", mime="text/markdown")


def render_item(i: int, item: dict) -> None:
    with st.chat_message("user"):
        st.markdown(item["question"])
    with st.chat_message("assistant", avatar="🩺"):
        res = item["result"]
        if res == "limit":
            st.info(f"**Demo limit reached.** This public demo answers {SESSION_LIMIT} new questions per "
                    "visit to stay within its free API quota. The example questions still work, or run "
                    "the app yourself from the GitHub repository.", icon="🔒")
        elif isinstance(res, QuotaExhausted):
            st.error("**Today's free Gemini quota is used up.** It resets at midnight Pacific time "
                     "(about 1:30 pm IST). Questions asked before still work instantly.", icon="⏳")
        elif isinstance(res, LLMRefusal):
            st.warning("Gemini declined to answer this question. Try rephrasing it.", icon="🛑")
        elif isinstance(res, Exception):
            st.error(f"Something went wrong: {type(res).__name__}: {res}", icon="⚠️")
        else:
            show_result(res, item["took"], f"fb-{i}", item)


# ----------------------------------------------------------------------- sidebar
refresh_if_rebuilt()
st.session_state.setdefault("history", [])
st.session_state.setdefault("new_questions", 0)

with st.sidebar:
    st.subheader("📚 Knowledge base")
    try:
        s, graph_docs, all_docs = knowledge_base(st.session_state.graph_mtime)
        ev = s.get("evidence", {})
        verified = ev.get("verified", 0) + ev.get("partial", 0)
        c1, c2, c3 = st.columns(3)
        c1.metric("STWs", s["docs"])
        c2.metric("Entities", s["nodes"])
        c3.metric("Facts", s["edges"])
        if s["edges"]:
            st.caption(f"✅ {verified / s['edges']:.0%} of facts verified against the source PDFs")

        by_spec = defaultdict(list)
        for d in all_docs.values():
            if d["doc_id"] in graph_docs:
                by_spec[d.get("specialty") or "Other"].append(d)
        with st.expander(f"Covered conditions ({len(graph_docs)})"):
            for spec in sorted(by_spec):
                st.markdown(f"**{spec}**")
                for d in sorted(by_spec[spec], key=lambda d: d["title"]):
                    icd = f" <small>· {', '.join(d['icd10'])}</small>" if d.get("icd10") else ""
                    link = f"[{d['title']}]({d['source_url']})" if d.get("source_url") else d["title"]
                    st.markdown(f"- {link}{icd}", unsafe_allow_html=True)
    except SystemExit as e:
        st.warning(str(e))

    if st.session_state.history:
        if st.button("Clear conversation", icon="🗑️", width="stretch"):
            st.session_state.history = []
            st.rerun()

    if SESSION_LIMIT:
        left = max(SESSION_LIMIT - st.session_state.new_questions, 0)
        st.caption(f"Demo: {left} of {SESSION_LIMIT} new questions left this visit. Example questions are unlimited.")
    st.divider()
    st.caption("**About this demo**  \n"
               "Independent project, not affiliated with or endorsed by ICMR.  \n"
               "Questions are sent to Google's Gemini API, so don't enter patient details.  \n"
               "For education only, not medical advice. Verify answers against the cited STW.")


# -------------------------------------------------------------------------- main
st.title("🩺 Clinical Q&A")
st.caption("Answers from a knowledge graph built from ICMR Standard Treatment Workflows. "
           "Every fact is cited to its PDF page.")
with st.expander("ℹ️ About this demo -- please read", expanded=not st.session_state.history):
    st.markdown(
        "- **Independent project.** Built on publicly available ICMR Standard Treatment Workflows; "
        "**not affiliated with or endorsed by ICMR**. Each answer links to the official PDF.\n"
        "- **No patient details.** Questions are sent to Google's Gemini API. Do not enter names or any "
        "patient-identifiable information.\n"
        "- **Not medical advice.** Answers come only from the STWs in the knowledge graph and can be incomplete "
        "or wrong. For education and demonstration only; always check the cited source and use clinical judgement.")

for i, item in enumerate(st.session_state.history):
    render_item(i, item)

pending_q = st.session_state.pop("pending", None)
if not st.session_state.history and not pending_q:
    st.markdown("#### Try a question")
    cols = st.columns(2, gap="large")
    for idx, (group, questions) in enumerate(EXAMPLES.items()):
        with cols[idx % 2]:
            st.markdown(f"**{group}**")
            for q_ in questions:
                if st.button(q_, key=f"ex-{q_}", width="stretch"):
                    st.session_state.pending = q_
                    st.rerun()

typed = st.chat_input("Ask about a condition covered by the STWs (no patient details)…")
question = (typed or pending_q or "").strip()
if question:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant", avatar="🩺"):
        item = run_question(question)
    st.session_state.history.append(item)
    st.rerun()
