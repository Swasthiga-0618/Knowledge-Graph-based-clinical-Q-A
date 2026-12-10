"""Step 4: retrieval.

KG retrieval   = link question terms to graph nodes (BM25 over names + aliases)
                 -> expand 1-2 hops (through Condition nodes)
                 -> rank facts by relation intent + lexical overlap
                 + a few supporting text chunks from the same documents.
Baseline       = BM25 over text chunks only (classic RAG, no graph).
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from difflib import get_close_matches

from rank_bm25 import BM25Okapi

from .graph import GraphStore

STOP = set("a an the of for in on at to and or is are was what which when how should be with by from "
           "patient patients does do i can as it its this that per "
           # Generic question words: they drive INTENT (matched on the raw question) but must
           # not link entities -- "danger signs" was linking "Dengue with warning signs".
           "sign symptom need urgent urgently".split())

# Words that describe the patient or severity. They help rank facts but can't, on their own,
# link a graph node: "child" alone was linking "Fever in Children" to a diarrhoea question.
GENERIC = set("child adult infant neonate woman man pregnant pregnancy elderly old year age month "
              "severe acute moderate mild chronic type syndrome disease condition case stage "
              "recommended recommend first line best common usual".split())

# Words that say what is being asked (they drive INTENT, below), not what it is about.
# "dose" was linking "low dose methylxanthines" to every dosing question.
ASK_WORDS = set("treat treatment drug medicine medication dose dosage manage management managed therapy "
                "give given prescribe antibiotic regimen refer referral referred escalate transfer hospital "
                "admission admit test investigation investigate diagnose diagnosis diagnosed confirm danger "
                "warning flag emergency symptom feature clinical presentation avoid contraindicated "
                "contraindication safe complication prevent prevention prophylaxis risk differential done "
                "used use inhaler avoided avoiding given recommended indicated".split())

# Lay / Latin terms -> the word used in STW entity names (applied after stemming).
SYNONYMS = {"febrile": "fever", "pyrexia": "fever", "pyrexial": "fever", "kid": "child", "kids": "child",
            "malnourished": "malnutrition", "undernourished": "malnutrition", "wheezing": "wheeze",
            "paediatric": "child", "pediatric": "child", "newborn": "neonate", "neonatal": "neonate"}

# Question cue -> relations it is asking about.
INTENT = {
    r"treat|drug|medic|dose|dosage|manage|therap|give|prescri|antibiot|first.?line|regimen": {"TREATED_WITH", "ADVISE"},
    r"refer|referral|escalat|transfer|higher centre|hospital": {"REFER_TO", "MANAGED_AT"},
    r"test|investigat|diagnos|lab|confirm|x.?ray|scan": {"DIAGNOSED_BY", "DIFFERENTIAL_DIAGNOSIS"},
    # Words describing the patient ("severe", "child", "pregnant") are deliberately NOT
    # intent cues: they appear in condition names / patient groups, not in what is asked.
    r"danger|warning|red.?flag|emergency": {"HAS_RED_FLAG", "REFER_TO"},
    r"symptom|present|sign|feature|clinical": {"HAS_SYMPTOM", "HAS_SIGN"},
    r"contraindicat|avoid|not (be )?given|safe": {"CONTRAINDICATED_IN"},
    r"complicat": {"HAS_COMPLICATION"},
    r"prevent|prophyla|vaccin": {"PREVENTED_BY"},
    r"risk": {"HAS_RISK_FACTOR"},
    r"differential|mimic|confused": {"DIFFERENTIAL_DIAGNOSIS"},
}


def words(s: str) -> list[str]:
    """Lower-case words with British/Indian medical spellings folded to American ones,
    applied identically to questions, node names and chunks so either spelling matches:
    diarrhoea->diarrhea, anaemia->anemia, oedema->edema, haemoglobin->hemoglobin,
    paediatric->pediatric, foetal->fetal.
    Also a light stemmer (children->child, signs->sign) and SYNONYMS (febrile->fever)."""
    out = []
    for w in re.findall(r"[a-z0-9]+", s.lower()):
        if w in SYNONYMS:
            w = SYNONYMS[w]
        w = w.replace("ae", "e").replace("oe", "e")
        if w == "children":
            w = "child"
        elif len(w) > 4 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
            w = w[:-1]  # plural -> singular (sepsis, virus, abscess untouched)
        out.append(SYNONYMS.get(w, w))
    return out


def tokens(s: str) -> list[str]:
    return [t for t in words(s) if t not in STOP and len(t) > 1]


@dataclass
class Context:
    facts: list[dict] = field(default_factory=list)    # each has "ref" like F1
    chunks: list[dict] = field(default_factory=list)   # each has "ref" like C1
    linked: list[dict] = field(default_factory=list)   # linked graph nodes
    unknown_terms: list[str] = field(default_factory=list)  # question words found in no STW

    def render(self) -> str:
        parts = []
        if self.unknown_terms:
            parts.append("NOTE: these question terms do not appear in any of the STW documents: "
                         + ", ".join(self.unknown_terms) + "\n")
        if self.facts:
            parts.append("KNOWLEDGE GRAPH FACTS:")
            parts += [f"[{f['ref']}] {fact_text(f)}" for f in self.facts]
        if self.chunks:
            parts.append("\nSUPPORTING TEXT FROM STW DOCUMENTS:")
            parts += [f"[{c['ref']}] ({c['file']}, p.{c['page']}) {c['text']}" for c in self.chunks]
        return "\n".join(parts) if parts else "(no relevant context found)"

    def sources(self) -> dict[str, dict]:
        out = {f["ref"]: {"file": f.get("file"), "doc_id": f.get("doc_id"), "page": f.get("page"),
                          "evidence": f.get("evidence"), "evidence_status": f.get("evidence_status")}
               for f in self.facts}
        # Chunks are the PDF's own text, so they are verified by definition.
        out.update({c["ref"]: {"file": c["file"], "doc_id": c.get("doc_id"), "page": c["page"],
                               "evidence": c["text"][:200], "evidence_status": "source text"}
                    for c in self.chunks})
        return out


def fact_text(f: dict) -> str:
    quals = [f"{k.replace('_', ' ')}: {f[k]}" for k in
             ("line_of_treatment", "dose", "route", "frequency", "duration",
              "patient_group", "care_level", "condition_note") if f.get(k)]
    q = f" | {'; '.join(quals)}" if quals else ""
    src = f" (source: {f.get('file')}, p.{f.get('page')})" if f.get("file") else ""
    return f"{f['source_name']} ({f['source_type']}) -[{f['relation']}]-> {f['target_name']} ({f['target_type']}){q}{src}"


class ChunkIndex:
    def __init__(self, chunks: list[dict]) -> None:
        self.chunks = chunks
        toks = [tokens(c["text"]) or ["_"] for c in chunks]
        self.tok_sets = [set(t) for t in toks]
        self.bm25 = BM25Okapi(toks) if chunks else None

    def search(self, query: str, k: int = 5, docs: set[str] | None = None) -> list[dict]:
        if not self.bm25:
            return []
        q = tokens(query)
        scores = self.bm25.get_scores(q)
        # Filter on real token overlap, not score > 0: in small corpora BM25 IDF goes
        # negative for terms present in most chunks, which would hide relevant ones.
        qs = set(q)
        hits = [i for i in range(len(self.chunks)) if qs & self.tok_sets[i]
                and (not docs or self.chunks[i]["doc_id"] in docs)]
        out = [self.chunks[i] for i in sorted(hits, key=lambda i: scores[i], reverse=True)]
        return out[:k]


class KGRetriever:
    """Graph retrieval with a relevance cut-off.

    min_ratio   facts scoring below this fraction of the best fact are dropped, so the
                prompt holds only what is relevant (max_facts is just an upper bound)
    """

    def __init__(self, store: GraphStore, chunk_index: ChunkIndex | None = None,
                 min_ratio: float = 0.5, edges: list[dict] | None = None) -> None:
        self.store = store
        self.chunk_index = chunk_index
        self.min_ratio = min_ratio
        self.nodes = store.nodes()
        docs = [tokens(" ".join([n["name"], *n.get("aliases", [])])) or ["_"] for n in self.nodes]
        self.tok_sets = [set(d) for d in docs]
        self.bm25 = BM25Okapi(docs) if self.nodes else None
        # word -> documents it appears in (graph names + PDF text): used to spot question
        # terms that no STW mentions, and to tell distinctive words from common ones.
        self.word_docs: dict[str, set[str]] = defaultdict(set)
        for n, toks in zip(self.nodes, self.tok_sets):
            for t in toks:
                self.word_docs[t].update(n.get("docs", []))
        # The graph's own quoted evidence and qualifiers give a vocabulary per document, so
        # this works from graph.json alone (no PDF text needed, e.g. in a fresh clone).
        for e in edges or []:
            blob = " ".join(str(e.get(k) or "") for k in
                            ("evidence", "condition_note", "dose", "patient_group", "care_level"))
            for t in set(tokens(blob)):
                self.word_docs[t].add(e["doc_id"])
        for c in (chunk_index.chunks if chunk_index else []):
            for t in set(tokens(c["text"])):
                self.word_docs[t].add(c["doc_id"])
        all_docs = set().union(*self.word_docs.values()) if self.word_docs else set()
        # A word in <= 25% of the STWs (e.g. "dengue") says what the question is about;
        # one in most of them (e.g. "fever") does not.
        self.distinctive_max = max(2, round(0.25 * len(all_docs)))
        self.vocab = list(self.word_docs)

    @staticmethod
    def content_words(question: str) -> set[str]:
        return {t for t in tokens(question) if t not in GENERIC and t not in ASK_WORDS and not t.isdigit()}

    def unknown_terms(self, question: str) -> list[str]:
        """Content words of the question that no STW contains (allowing for typos)."""
        out = []
        for w in sorted(self.content_words(question)):
            if w in self.word_docs or len(w) < 4:
                continue
            if not get_close_matches(w, self.vocab, n=1, cutoff=0.8):
                out.append(w)
        return out

    def link(self, question: str, k: int = 6) -> list[dict]:
        return [n for _, n, _ in self._link(question, k)]

    def _link(self, question: str, k: int = 6) -> list[tuple[float, dict, bool]]:
        """[(score, node, phrase_matched)], best first."""
        if not self.bm25:
            return []
        q = tokens(question)
        scores = self.bm25.get_scores(q)
        qtext = " " + " ".join(words(question)) + " "
        content = self.content_words(question)
        best = []
        qs = set(q)
        for i, n in enumerate(self.nodes):
            overlap = qs & self.tok_sets[i]
            phrase = False
            for name in [n["name"], *n.get("aliases", [])]:
                nn = " " + " ".join(words(name)) + " "
                if len(nn) > 3 and nn in qtext:
                    phrase = True
            # A node must share at least one *content* word with the question (or be named
            # in it verbatim); patient/severity/ask words alone don't count.
            if not phrase and not (overlap & content):
                continue
            s = max(scores[i], 0.0) + len(overlap) + (5 if phrase else 0)
            if n["type"] == "Condition":
                s *= 1.5
            best.append((s, n, phrase))
        best.sort(key=lambda x: x[0], reverse=True)
        if not best:
            return []
        top = best[0][0]
        return [b for b in best[:k] if b[0] >= 0.35 * top]

    def _on_topic(self, question: str, linked: list[tuple[float, dict, bool]], unknown: list[str]) -> bool:
        """False when the question is about something the STWs don't cover.

        If the question has a word no STW contains (e.g. "typhoid"), the graph facts are kept
        only when a linked node matches a distinctive word of the question (one that appears
        in few STWs, like "dengue") -- not just a common one like "fever".
        """
        if not unknown:
            return True
        content = self.content_words(question)
        for _, n, _ in linked:
            for w in content & self.tok_sets[self.nodes.index(n)]:
                if len(self.word_docs.get(w, ())) <= self.distinctive_max:
                    return True
        return False

    def retrieve(self, question: str, max_facts: int = 60, n_chunks: int = 3) -> Context:
        scored_links = self._link(question)
        unknown = self.unknown_terms(question)
        if not self._on_topic(question, scored_links, unknown):
            return Context(unknown_terms=unknown)  # nothing relevant: let the model say "not covered"
        linked = [n for _, n, _ in scored_links]
        facts = self.store.neighborhood([n["id"] for n in linked], hops=2) if linked else []

        wanted = set().union(*[rels for pat, rels in INTENT.items() if re.search(pat, question.lower())] or [set()])
        qtok = set(tokens(question))
        linked_ids = {n["id"] for n in linked}

        def score(f: dict) -> float:
            touches = f["source"] in linked_ids or f["target"] in linked_ids
            # Facts two steps away (e.g. other drugs of a condition that uses the asked-about
            # drug) get half the intent bonus, so they only survive the cut-off when nothing
            # closer answers the question.
            s = (3.0 if touches else 1.5) if f["relation"] in wanted else 0.0
            s += 2.0 * (f["source"] in linked_ids) + 1.0 * (f["target"] in linked_ids)
            blob = " ".join(str(f.get(k) or "") for k in
                            ("target_name", "patient_group", "care_level", "condition_note", "line_of_treatment"))
            s += 0.5 * len(qtok & set(tokens(blob)))
            return s

        # Ties broken by fact content so the prompt (and answer-cache key) is identical every run.
        ranked = sorted(((score(f), f) for f in facts),
                        key=lambda sf: (-sf[0], sf[1]["source"], sf[1]["relation"], sf[1]["target"],
                                        str(sf[1].get("page")), json.dumps(sf[1], sort_keys=True, default=str)))
        if ranked:
            cut = self.min_ratio * ranked[0][0]
            ranked = [sf for sf in ranked if sf[0] >= cut and sf[0] > 0]
        facts = [f for _, f in ranked[:max_facts]]
        ctx = Context(linked=linked, unknown_terms=unknown)
        ctx.facts = [{**f, "ref": f"F{i}"} for i, f in enumerate(facts, 1)]
        if self.chunk_index and n_chunks:
            docs = {d for n in linked for d in n.get("docs", [])} or None
            ctx.chunks = [{**c, "ref": f"C{i}"} for i, c in
                          enumerate(self.chunk_index.search(question, k=n_chunks, docs=docs), 1)]
        return ctx


class BaselineRetriever:
    def __init__(self, chunk_index: ChunkIndex) -> None:
        self.chunk_index = chunk_index

    def retrieve(self, question: str, k: int = 6) -> Context:
        return Context(chunks=[{**c, "ref": f"C{i}"} for i, c in enumerate(self.chunk_index.search(question, k=k), 1)])
