"""Offline tests for graph building and retrieval (no API calls).

The fixture below is SYNTHETIC test data to exercise the code paths --
it is not clinical guidance and not taken from any STW.
"""
from kgqa.graph.build import build_graph, stats
from kgqa.graph.stores import NetworkXStore
from kgqa.retrieval import ChunkIndex, KGRetriever, fact_text

FIXTURE = [{
    "doc_id": "test-doc-a", "file": "test_a.pdf", "primary_condition": "Condition Alpha",
    "entities": [
        {"name": "Condition Alpha", "type": "Condition", "aliases": ["CA"]},
        {"name": "Drug One", "type": "Drug", "aliases": ["D1"]},
        {"name": "Drug Two", "type": "Drug", "aliases": []},
        {"name": "Persistent symptom X", "type": "RedFlag", "aliases": []},
        {"name": "Secondary care", "type": "CareLevel", "aliases": []},
        {"name": "Test Q", "type": "Investigation", "aliases": []},
    ],
    "relations": [
        {"source": "Condition Alpha", "relation": "TREATED_WITH", "target": "Drug One",
         "line_of_treatment": "first-line", "dose": "TEST-DOSE-1", "patient_group": "adults",
         "page": 1, "evidence": "fixture"},
        {"source": "CA", "relation": "TREATED_WITH", "target": "D1",  # alias + duplicate -> dedup
         "line_of_treatment": "first-line", "dose": "TEST-DOSE-1", "patient_group": "adults",
         "page": 1, "evidence": "fixture"},
        {"source": "Condition Alpha", "relation": "TREATED_WITH", "target": "Drug Two",
         "line_of_treatment": "second-line", "page": 1, "evidence": "fixture"},
        {"source": "Condition Alpha", "relation": "HAS_RED_FLAG", "target": "Persistent symptom X",
         "page": 1, "evidence": "fixture"},
        {"source": "Condition Alpha", "relation": "REFER_TO", "target": "Secondary care",
         "condition_note": "if red flag present", "page": 2, "evidence": "fixture"},
        {"source": "Condition Alpha", "relation": "DIAGNOSED_BY", "target": "Test Q", "page": 1, "evidence": "fixture"},
        {"source": "Condition Alpha", "relation": "TREATED_WITH", "target": "Unlisted entity",  # dangling -> dropped
         "page": 1, "evidence": "fixture"},
    ],
}, {
    "doc_id": "test-doc-b", "file": "test_b.pdf", "primary_condition": "Condition Beta",
    "entities": [
        {"name": "Condition Beta", "type": "Condition", "aliases": []},
        {"name": "D1", "type": "Drug", "aliases": []},  # alias from doc A -> must merge into Drug One
    ],
    "relations": [
        {"source": "Condition Beta", "relation": "TREATED_WITH", "target": "D1", "page": 1, "evidence": "fixture"},
    ],
}]


def _graph():
    return build_graph(FIXTURE)


def test_build_merges_aliases_and_dedups():
    g = _graph()
    names = {n["name"] for n in g["nodes"]}
    assert "D1" not in names and "Drug One" in names          # alias resolved across docs
    drug = next(n for n in g["nodes"] if n["name"] == "Drug One")
    assert drug["docs"] == ["test-doc-a", "test-doc-b"]
    s = stats(g)
    assert s["relation_types"]["TREATED_WITH"] == 3             # dup removed, dangling dropped
    assert s["docs"] == 2


def test_retrieval_links_and_ranks_by_intent():
    store = NetworkXStore()
    store.load(_graph())
    chunks = [{"chunk_id": "a#1", "doc_id": "test-doc-a", "file": "test_a.pdf", "page": 2,
               "text": "Refer Condition Alpha to secondary care if red flag present."}]
    r = KGRetriever(store, ChunkIndex(chunks))

    ctx = r.retrieve("When should Condition Alpha be referred?")
    assert ctx.linked[0]["name"] == "Condition Alpha"
    assert ctx.facts[0]["relation"] == "REFER_TO"
    assert ctx.chunks and ctx.chunks[0]["page"] == 2

    ctx = r.retrieve("What is the first-line drug treatment for CA?")
    assert ctx.facts[0]["relation"] == "TREATED_WITH"
    assert "TEST-DOSE-1" in fact_text(ctx.facts[0])
    assert "[F1]" in ctx.render()


def test_drug_question_reaches_conditions_via_two_hops():
    store = NetworkXStore()
    store.load(_graph())
    ctx = KGRetriever(store).retrieve("Which conditions use Drug One?")
    conds = {f["source_name"] for f in ctx.facts if f["relation"] == "TREATED_WITH"}
    assert conds == {"Condition Alpha", "Condition Beta"}


def test_unknown_question_links_nothing():
    store = NetworkXStore()
    store.load(_graph())
    assert KGRetriever(store).retrieve("zzzz qqqq").facts == []


def test_groq_strict_schema_and_call_path(monkeypatch):
    """Groq path with a fake client: strict schema shape + parsing (no network)."""
    import json
    from types import SimpleNamespace
    from kgqa import llm
    from pydantic import BaseModel

    class Answer(BaseModel):
        answer: str
        used_refs: list[str]
        answerable: bool

    sch = llm._strict_schema(Answer.model_json_schema())
    assert sch["additionalProperties"] is False
    assert set(sch["required"]) == {"answer", "used_refs", "answerable"}

    seen = {}

    def fake_create(**kw):
        seen.update(kw)
        msg = SimpleNamespace(content=json.dumps({"answer": "x [F1]", "used_refs": ["F1"], "answerable": True}))
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=msg)])

    fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))
    monkeypatch.setattr(llm, "_groq_client", lambda: fake)
    out = llm.parse(system="s", content="q", output=Answer, effort="low",
                    provider="groq", model="openai/gpt-oss-120b")
    assert out.used_refs == ["F1"] and out.answerable
    assert seen["response_format"]["json_schema"]["strict"] is True
    assert seen["reasoning_effort"] == "low"


def test_model_fallback_skips_exhausted_models(monkeypatch):
    """When a model's daily quota is gone, parse() moves to the next model and remembers it."""
    from kgqa import llm
    from pydantic import BaseModel

    class Answer(BaseModel):
        answer: str
        used_refs: list[str]
        answerable: bool

    calls = []

    def fake_gemini(system, parts, output, effort, max_tokens, model):
        calls.append(model)
        if model == "m1":
            raise llm.QuotaExhausted("daily quota used up")
        if model == "m2":
            raise llm.ModelUnavailable("not found")
        return Answer(answer="ok", used_refs=[], answerable=True)

    monkeypatch.setattr(llm, "_gemini_parse", fake_gemini)
    monkeypatch.setattr(llm, "_SKIP", {})
    kw = dict(system="s", content="q", output=Answer, effort="low", provider="gemini")
    assert llm.parse(model=["m1", "m2", "m3"], **kw).answer == "ok"
    assert calls == ["m1", "m2", "m3"] and llm.last_model_used() == "m3"
    calls.clear()
    llm.parse(model=["m1", "m2", "m3"], **kw)       # exhausted models are skipped next time
    assert calls == ["m3"]
    monkeypatch.setattr(llm, "_SKIP", {m: 4e9 for m in ("m1", "m2", "m3")})
    import pytest
    with pytest.raises(llm.QuotaExhausted):
        llm.parse(model=["m1", "m2", "m3"], **kw)


def test_british_and_american_spellings_match():
    from kgqa.graph.build import norm
    assert norm("Diarrhoea") == norm("Diarrhea")
    assert norm("Anaemia") == norm("anemia")
    store = NetworkXStore()
    store.load(build_graph([{
        "doc_id": "d", "file": "d.pdf", "primary_condition": "Diarrhea",
        "entities": [{"name": "Diarrhea", "type": "Condition", "aliases": []},
                     {"name": "Secondary care", "type": "CareLevel", "aliases": []}],
        "relations": [{"source": "Diarrhea", "relation": "REFER_TO", "target": "Secondary care",
                       "page": 1, "evidence": "fixture"}],
    }]))
    ctx = KGRetriever(store).retrieve("When should a child with diarrhoea be referred?")
    assert ctx.linked and ctx.linked[0]["name"] == "Diarrhea"
    assert ctx.facts[0]["relation"] == "REFER_TO"


def test_word_normalisation_plurals_synonyms_spelling():
    from kgqa.retrieval import tokens, words
    assert words("Febrile children") == ["fever", "child"]
    assert words("Diarrhoea") == ["diarrhea"]
    assert words("sepsis abscess virus") == ["sepsis", "abscess", "virus"]  # not de-pluralised
    assert "sign" not in tokens("What are the danger signs?")               # generic, not linked


def _ctx():
    from kgqa.retrieval import Context
    return Context(
        facts=[{"ref": "F1", "source": "a", "target": "b", "source_name": "Diarrhea", "source_type": "Condition",
                "target_name": "ORS", "target_type": "Drug", "relation": "TREATED_WITH",
                "file": "1725952338_paediatrics_diarrhea.pdf", "page": 1, "evidence": "Give ORS 75 ml/kg over 4 h"}],
        chunks=[{"ref": "C1", "file": "1726568620_neonatal_jaundice.pdf", "page": 1, "doc_id": "x",
                 "text": "Refer if jaundice appears in first 24 hours"}])


def test_structured_answer_numbered_citations_and_table(monkeypatch):
    from kgqa import qa
    monkeypatch.setattr(qa, "_documents_by_file", lambda: {})  # title from file name only
    from kgqa.qa import ClinicalAnswer, DoseRow, Item, _number_refs, doc_title, render_markdown, render_sources
    assert doc_title("1725952338_paediatrics_diarrhea.pdf") == "Diarrhea STW (Paediatrics)"
    assert doc_title("1726568620_neonatal_jaundice.pdf") == "Neonatal Jaundice STW"
    ans = ClinicalAnswer(
        answerable=True, summary="Give ORS.", summary_refs=["F1"],
        treatment=[DoseRow(drug="ORS", dose="75 ml/kg", route="oral", frequency="", duration="4 h",
                           patient_group="children", when="some dehydration", refs=["F1"])],
        referral=[Item(text="Jaundice in first 24 h", refs=["C1", "F99"])],  # unknown ref ignored
        red_flags=[], investigations=[], other=[])
    num, cites = _number_refs(ans, _ctx())
    assert num == {"F1": 1, "C1": 2} and [c["n"] for c in cites] == [1, 2]
    md = render_markdown(ans, num)
    assert "Give ORS. [1]" in md and "| ORS | 75 ml/kg | oral | – |" in md
    assert "**Referral criteria**" in md and "Jaundice in first 24 h [2]" in md and "Red flags" not in md
    src = render_sources(cites)
    assert '[1] Diarrhea STW (Paediatrics), p.1 -- "Give ORS 75 ml/kg over 4 h"' in src


def test_answer_cache_avoids_second_llm_call(monkeypatch, tmp_path):
    from kgqa import qa
    from kgqa.qa import ClinicalAnswer
    calls = []

    def fake_parse(**kw):
        calls.append(1)
        return ClinicalAnswer(answerable=True, summary="x", summary_refs=["F1"], treatment=[],
                              referral=[], red_flags=[], investigations=[], other=[])

    monkeypatch.setattr(qa, "parse", fake_parse)
    monkeypatch.setattr(qa, "_CACHE_FILE", tmp_path / "cache.json")
    monkeypatch.setattr(qa, "_cache", None)
    r1 = qa.answer("q?", _ctx(), "kg")
    r2 = qa.answer("q?", _ctx(), "kg")
    assert len(calls) == 1 and not r1.cached and r2.cached and r2.answer == r1.answer
    qa.answer("different question?", _ctx(), "kg")
    assert len(calls) == 2


PAGE = ("DIARRHEA ICD-10-R19.7 Manage in clinic /daycare facility with recommended amount of ORS (75ml /kg) "
        "over 4hour period. REFER TO HOSPITAL • Severe dehydration")


def _rel(evidence, dose=None, page=1):
    return {"source": "Diarrhea", "relation": "TREATED_WITH", "target": "ORS", "dose": dose,
            "evidence": evidence, "page": page}


def test_evidence_check_catches_invented_quote_and_wrong_dose():
    from kgqa.verify import DocText, check
    doc = DocText({1: PAGE})
    assert check(_rel("recommended amount of ORS (75ml /kg) over 4hour period", "75 ml/kg"), doc)["status"] == "verified"
    assert check(_rel("Give ORS 75 ml/kg over 4 hours", "75 ml/kg"), doc)["status"] == "partial"     # paraphrase
    assert check(_rel("Give zinc 20 mg daily for 14 days"), doc)["status"] == "unverified"          # invented
    bad = check(_rel("recommended amount of ORS (75ml /kg) over 4hour period", "100 ml/kg"), doc)   # wrong dose
    assert bad["status"] == "unverified" and bad["missing_numbers"] == ["100"]
    assert check(_rel(""), doc)["status"] == "unverified"
    assert check(_rel("anything"), None)["status"] == "unchecked"


def test_build_drops_unsupported_facts_and_corrects_page():
    ex = [{"doc_id": "d", "file": "d.pdf", "model": "m", "sha256": "abc",
           "entities": [{"name": "Diarrhea", "type": "Condition", "aliases": []},
                        {"name": "ORS", "type": "Drug", "aliases": []},
                        {"name": "Zinc", "type": "Drug", "aliases": []}],
           "relations": [_rel("recommended amount of ORS (75ml /kg) over 4hour period", "75 ml/kg", page=1),
                         {**_rel("Give zinc 20 mg daily for 14 days", "20 mg"), "target": "Zinc"}]}]
    pages = {("d", 1): "cover page", ("d", 2): PAGE}
    g = build_graph(ex, pages=pages, documents={"d": {"doc_id": "d", "file": "d.pdf", "sha256": "xyz"}})
    assert [e["target"] for e in g["edges"]] == ["Drug:ors"] and g["edges"][0]["page"] == 2
    assert g["evidence_report"]["d"]["unverified"] == 1 and len(g["evidence_report"]["d"]["dropped"]) == 1
    assert g["documents"]["d"]["extraction"]["pdf_changed_since"] is True  # sha differs
    kept = build_graph(ex, pages=pages, evidence_policy="keep")
    assert len(kept["edges"]) == 2 and kept["edges"][1]["evidence_status"] == "unverified"
    assert stats(g)["dropped"] == 1


def test_changed_pdf_triggers_reextraction_and_backup(monkeypatch, tmp_path):
    import json
    from kgqa import extract
    from kgqa.ingest import sha256_file
    pdf, out = tmp_path / "a.pdf", tmp_path / "a.json"
    pdf.write_bytes(b"%PDF-1 v1")
    assert extract.needs_extraction(pdf, out, False) == "new"
    out.write_text(json.dumps({"sha256": sha256_file(pdf)}))
    assert extract.needs_extraction(pdf, out, False) is None
    assert extract.needs_extraction(pdf, out, True) == "forced"
    pdf.write_bytes(b"%PDF-1 v2")
    assert extract.needs_extraction(pdf, out, False) == "PDF changed"
    out.write_text(json.dumps({}))                                   # old extraction without a hash
    assert extract.needs_extraction(pdf, out, False) is None
    monkeypatch.setattr(extract, "BACKUP_DIR", tmp_path / "bk")
    extract.backup(out)
    assert len(list((tmp_path / "bk" / "extractions" / "a").glob("*.json"))) == 1


def _cutoff_graph():
    ex = [{"doc_id": "dia", "file": "dia.pdf",
           "entities": [{"name": "Diarrhea", "type": "Condition", "aliases": []},
                        {"name": "ORS", "type": "Drug", "aliases": []},
                        {"name": "Zinc", "type": "Drug", "aliases": []},
                        {"name": "Secondary care", "type": "CareLevel", "aliases": []}],
           "relations": [{"source": "Diarrhea", "relation": "TREATED_WITH", "target": "ORS", "dose": "75 ml/kg"},
                         {"source": "Diarrhea", "relation": "TREATED_WITH", "target": "Zinc", "dose": "20 mg"},
                         {"source": "Diarrhea", "relation": "REFER_TO", "target": "Secondary care",
                          "condition_note": "severe dehydration"}]},
          {"doc_id": "fev", "file": "fev.pdf",
           "entities": [{"name": "Fever in Children", "type": "Condition", "aliases": []},
                        {"name": "Paracetamol", "type": "Drug", "aliases": []},
                        {"name": "Ceftriaxone", "type": "Drug", "aliases": []}],
           "relations": [{"source": "Fever in Children", "relation": "TREATED_WITH", "target": "Paracetamol"},
                         {"source": "Fever in Children", "relation": "TREATED_WITH", "target": "Ceftriaxone"}]},
          {"doc_id": "sep", "file": "sep.pdf",
           "entities": [{"name": "Sepsis", "type": "Condition", "aliases": []},
                        {"name": "Ceftriaxone", "type": "Drug", "aliases": []},
                        {"name": "Normal saline", "type": "Drug", "aliases": []}],
           "relations": [{"source": "Sepsis", "relation": "TREATED_WITH", "target": "Ceftriaxone", "dose": "100 mg/kg"},
                         {"source": "Sepsis", "relation": "TREATED_WITH", "target": "Normal saline"}]}]
    chunks = [{"chunk_id": f"{d}#1", "doc_id": d, "file": f"{d}.pdf", "page": 1, "text": t} for d, t in
              [("dia", "diarrhea ORS zinc refer severe dehydration child fever"), ("fev", "fever in children paracetamol"),
               ("sep", "sepsis ceftriaxone normal saline child fever")]]
    store = NetworkXStore()
    store.load(build_graph(ex))
    return KGRetriever(store, ChunkIndex(chunks))


def test_generic_word_does_not_link_condition():
    r = _cutoff_graph()
    names = [n["name"] for n in r.link("When should a child with diarrhoea be referred?")]
    assert "Diarrhea" in names and "Fever in Children" not in names
    assert r.link("What dose is used for a child?") == []          # only patient/ask words


def test_cutoff_keeps_relevant_and_drops_distant_facts():
    r = _cutoff_graph()
    c = r.retrieve("Which conditions are treated with ceftriaxone?", max_facts=40)
    got = {(f["source_name"], f["target_name"]) for f in c.facts}
    assert got == {("Fever in Children", "Ceftriaxone"), ("Sepsis", "Ceftriaxone")}  # not paracetamol/saline
    c = r.retrieve("When should a child with diarrhoea be referred?", max_facts=40)
    assert c.facts[0]["relation"] == "REFER_TO"


def test_topic_missing_from_stws_returns_no_facts():
    r = _cutoff_graph()
    c = r.retrieve("What is the treatment for typhoid fever?", max_facts=40)
    assert c.facts == [] and c.chunks == [] and c.unknown_terms == ["typhoid"]
    assert "typhoid" in c.render()
    c = r.retrieve("What is the ceftriaxone dose in sepsis with thrombocytopenia?", max_facts=40)
    assert c.unknown_terms == ["thrombocytopenia"] and c.facts      # distinctive "sepsis" keeps it on topic
    assert r.unknown_terms("diarhea treatment") == []                # typo is not "unknown"


def test_quota_skip_expires_at_reset(monkeypatch):
    from kgqa import llm
    from pydantic import BaseModel

    class Out(BaseModel):
        x: int

    calls = []

    def fake(system, parts, output, effort, max_tokens, m):
        calls.append(m)
        if m == "m1" and len(calls) == 1:
            raise llm.QuotaExhausted("daily quota used up")
        return Out(x=1)

    monkeypatch.setattr(llm, "_gemini_parse", fake)
    monkeypatch.setattr(llm, "_SKIP", {})
    clock = [1_000_000.0]
    monkeypatch.setattr(llm.time, "time", lambda: clock[0])
    llm.parse(system="", content="q", output=Out, effort="low", model=["m1", "m2"], provider="gemini")
    llm.parse(system="", content="q", output=Out, effort="low", model=["m1", "m2"], provider="gemini")
    assert calls == ["m1", "m2", "m2"]                       # m1 skipped while its quota is out
    clock[0] = llm._SKIP["m1"] + 1                           # ...the daily reset passes
    llm.parse(system="", content="q", output=Out, effort="low", model=["m1", "m2"], provider="gemini")
    assert calls[-1] == "m1" and "m1" not in llm._SKIP       # and m1 is used again
    # reset time is midnight Pacific + 5 min, within the next 24 h
    import time as _t
    now = _t.time()
    assert 0 < llm.next_quota_reset(now) - now <= 24 * 3600 + 300


def test_last_model_is_per_thread(monkeypatch):
    import threading
    from kgqa import llm
    from pydantic import BaseModel

    class Out(BaseModel):
        x: int

    gate = threading.Barrier(2)

    def fake(system, parts, output, effort, max_tokens, m):
        gate.wait(timeout=5)  # both threads inside the call at once
        return Out(x=1)

    monkeypatch.setattr(llm, "_gemini_parse", fake)
    monkeypatch.setattr(llm, "_SKIP", {})
    seen = {}

    def worker(name, model):
        llm.parse(system="", content="q", output=Out, effort="low", model=model, provider="gemini")
        gate2.wait(timeout=5)    # both finished before either reads its model
        seen[name] = llm.last_model_used()

    gate2 = threading.Barrier(2)
    ts = [threading.Thread(target=worker, args=("a", "model-a")), threading.Thread(target=worker, args=("b", "model-b"))]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert seen == {"a": "model-a", "b": "model-b"}


def test_numbers_handle_separators_and_thresholds_are_checked():
    from kgqa.verify import DocText, check, numbers
    assert numbers("PLT <10,000/cumm") == numbers("<10.000/cumm") == {"10000"}
    assert numbers("1,00,000") == {"100000"} and numbers("0.125 mg") == {"0.125"}
    assert numbers("3-5ml/kg/hr") == {"3", "5"}
    doc = DocText({1: "REFER if platelet count <50,000 or infants <4 months. Na >145mmol/L"})
    ok = {"source": "X", "relation": "REFER_TO", "target": "Y", "evidence": "REFER if platelet count <50,000",
          "condition_note": "platelet count < 50000"}
    assert check(ok, doc)["status"] == "verified"
    wrong = {**ok, "condition_note": "platelet count < 20,000"}          # wrong referral threshold
    assert check(wrong, doc)["status"] == "unverified" and check(wrong, doc)["missing_numbers"] == ["20000"]
    wrong_age = {**ok, "patient_group": "infants < 6 months"}
    assert check(wrong_age, doc)["missing_numbers"] == ["6"]


def test_api_client_created_once_across_threads():
    import threading
    import time as _t
    from kgqa.llm import _singleton
    made = []

    @_singleton
    def client():
        _t.sleep(0.05)           # widen the race window
        made.append(object())
        return made[-1]

    got = []
    ts = [threading.Thread(target=lambda: got.append(client())) for _ in range(4)]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert len(made) == 1 and all(g is made[0] for g in got)


def test_demo_answers_served_without_api_call(monkeypatch, tmp_path):
    import json
    from kgqa import qa
    from kgqa.qa import ClinicalAnswer
    ctx = _ctx()
    key = qa._cache_key("demo q?", ctx)
    ans = ClinicalAnswer(answerable=True, summary="from demo", summary_refs=["F1"], treatment=[],
                         referral=[], red_flags=[], investigations=[], other=[])
    demo = tmp_path / "demo.json"
    demo.write_text(json.dumps({key: {"answer": ans.model_dump(), "model": "m"}}))
    monkeypatch.setattr(qa, "_CACHE_FILE", tmp_path / "none.json")
    monkeypatch.setattr(qa, "DEMO_CACHE_FILE", demo)
    monkeypatch.setattr(qa, "_cache", None)
    monkeypatch.setattr(qa, "_demo", None)
    monkeypatch.setattr(qa, "parse", lambda **kw: (_ for _ in ()).throw(AssertionError("API called")))
    r = qa.answer("demo q?", ctx, "kg")
    assert r.cached and r.answer.startswith("from demo")
