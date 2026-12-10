# Knowledge Graph-based Clinical Q&A (ICMR STWs)

A question-answering pipeline over the Indian Council of Medical Research (ICMR)
**Standard Treatment Workflows (STWs)**. An LLM (Gemini by default, Claude optional) reads each STW PDF and extracts a
clinical **knowledge graph** (conditions, symptoms, red flags, investigations, drugs
with doses, referral criteria, care levels). Every question is answered **from the
knowledge graph only**, and each fact is cited to its source PDF, page and quoted line.

> For education and decision support only. Not a substitute for clinical judgement.

## Quick start (try it in 2 minutes)

The repository includes a **prebuilt knowledge graph** (`data/processed/graph.json`, built from
10 paediatric and pulmonology STWs), so you can ask questions straight away, without
downloading PDFs or running extraction:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
copy .env.example .env        # then put your free Gemini key in .env: GEMINI_API_KEY=...
streamlit run app/streamlit_app.py
```

Get a free key at https://aistudio.google.com/apikey. The app opens at http://localhost:8501.
Try one of the example questions, or from the command line:

```powershell
python -m kgqa ask "Which conditions are treated with ceftriaxone, and at what dose?"
```

The graph holds extracted facts with short quotes and links to the official ICMR PDFs. The
PDFs themselves are not included, since ICMR does not permit redistribution. To rebuild the
graph from the PDFs or add more STWs, follow *Setup* and *Run* below.

## Deploy a public demo (Streamlit Community Cloud, free)

1. Sign in at https://share.streamlit.io with the GitHub account that owns this repo.
2. **Create app** → repository `Swasthiga-0618/Knowledge-Graph-based-clinical-Q-A`, branch
   `main`, main file `app/streamlit_app.py`.
3. **Advanced settings** → Python 3.13, and in **Secrets** add:
   ```toml
   GEMINI_API_KEY = "your-key"
   KGQA_SESSION_LIMIT = "10"
   ```
4. **Deploy**, then make the app public under *App settings → Sharing*.

The example questions are pre-answered in `data/demo_answers.json`, so they respond instantly
and use no API quota. `KGQA_SESSION_LIMIT` caps new questions per visitor so the free Gemini
quota isn't used up. After rebuilding the graph, run `python scripts/build_demo_cache.py`
and push. Every push redeploys the app automatically.

## Architecture

```
STW PDFs ──► ingest (PyMuPDF: page text, metadata, ICD-10 codes)
   │                         │
   └──► extract (Gemini reads each PDF, structured output = schema.py)
            │                │
            ▼                ▼
        build graph: alias merge, dedup, evidence check against the PDF text
            │
            ▼
        NetworkX (in memory) / Neo4j
            │
question ─► entity linking (names + aliases) ─► 1–2 hop expansion via Condition nodes
         ─► rank facts by intent, relevance cut-off
         ─► Gemini answers ONLY from the graph facts, cites each one
```

| Path | What it does |
|---|---|
| `src/kgqa/schema.py` | Entity and relation types, plus qualifiers (dose, route, duration, patient group, care level, branch condition, page, evidence) |
| `src/kgqa/ingest.py` | Reads PDF text (for evidence checks and vocabulary) and document metadata |
| `src/kgqa/llm.py` | Provider-neutral structured-output calls (Gemini, Groq or Claude) |
| `src/kgqa/extract.py` | The LLM extracts the graph from each PDF (cached in `data/processed/extractions/`) |
| `src/kgqa/graph/` | Graph merge and normalisation; NetworkX and Neo4j backends |
| `src/kgqa/retrieval.py` | Knowledge-graph retriever (entity linking, expansion, ranking, cut-off) |
| `src/kgqa/qa.py` | Grounded answer generation with citations and abstention |
| `eval/` | Question drafting (for human review), evaluation, retrieval probe |
| `app/streamlit_app.py` | Chat web UI with sources, graph view, feedback and download |

### Graph schema

**Nodes:** Condition, Symptom, Sign, RedFlag, Investigation, Drug, Procedure, Advice,
Complication, RiskFactor, PatientGroup, CareLevel

**Edges:** HAS_SYMPTOM, HAS_SIGN, HAS_RED_FLAG, HAS_RISK_FACTOR, HAS_COMPLICATION,
DIFFERENTIAL_DIAGNOSIS, DIAGNOSED_BY, TREATED_WITH, CONTRAINDICATED_IN, ADVISE,
MANAGED_AT, REFER_TO, PREVENTED_BY. Every edge carries `doc_id`, `page` and a verbatim
`evidence` snippet.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
copy .env.example .env
```

**Gemini API key (all steps by default):** create a key at https://aistudio.google.com/apikey
and put it in `.env` as `GEMINI_API_KEY=...`. Gemini does everything: extraction, answering
and evaluation grading.

**Model fallback chains:** free-tier quotas are counted per model per day (about 20 requests
each). Each task therefore has an ordered list of models, and when one model's daily quota is
used up the next one is used automatically:

| Task | Default chain |
|---|---|
| Extraction (reads PDFs) | `gemini-3.8-flash` → `3.7-flash` → `3.6-flash` → `3.5-flash` |
| Answering and grading | `gemini-3.5-flash-lite` → `3.1-flash-lite` → `3.5-flash` → `3.6-flash` |

You can override the chains with comma-separated lists in `KGQA_MODEL` and
`KGQA_ANSWER_MODEL`. Each extraction records which model produced it (the `model` field in
`data/processed/extractions/*.json`). Quotas reset at midnight Pacific time.

**Groq (optional):** set `KGQA_ANSWER_PROVIDER=groq` and `GROQ_API_KEY` to answer and grade
on Groq's free tier (about 1,000 requests a day) instead.

**Claude instead (optional):** set `KGQA_LLM_PROVIDER=anthropic` and `ANTHROPIC_API_KEY`.
The default model is then `claude-opus-5-5`.

**Graph backend:** NetworkX is the default and needs no setup. To use Neo4j (for
example the free tier of AuraDB), set `KGQA_GRAPH_BACKEND=neo4j` and the `NEO4J_*`
values in `.env`.

## Run

1. Put the STW PDFs in `data/raw/`. You can either:
   - download them by hand from the official ICMR STW page, or
   - list their URLs in `data/stw_urls.txt` and run `python scripts/download_pdfs.py`.
2. Run the pipeline:

```powershell
python -m kgqa ingest
python -m kgqa extract --limit 3     # trial run on 3 PDFs first
python -m kgqa extract               # the rest; results are cached per PDF
python -m kgqa build
python -m kgqa ask "When should a patient with dengue be referred to a higher centre?" --show-context
streamlit run app/streamlit_app.py
```

## Adding more PDFs

Drop the new STW PDFs into `data/raw/` (or add their URLs to `data/stw_urls.txt` and run
`python scripts/download_pdfs.py`), then run:

```powershell
python -m kgqa update
```

This re-indexes the text, extracts **only the new PDFs** (finished ones are cached), and rebuilds
the graph. Restart the Streamlit app afterwards. To redo specific PDFs, for example with a
stronger model, run:

```powershell
python -m kgqa extract --only fever_in_children sepsis --force
```

## Relevance cut-off (retrieval)

The graph retriever sends Gemini only the facts that are relevant, not a fixed 40:

- **Linking needs a content word.** Patient and severity words (child, severe, acute…) and
  question words (dose, treatment, refer…) can't link a graph node on their own. Before,
  "child" linked *Fever in Children* to a diarrhoea question.
- **Facts below half the best fact's score are dropped.** Facts two steps away, such as the
  other drugs of a condition that uses the drug asked about, get half the intent bonus, so
  they survive only when nothing closer answers the question. `KGQA_MAX_FACTS` (40) is now
  just an upper limit.
- **Topics the STWs don't cover get no facts.** A question word that appears in no STW
  ("typhoid", "insulin"), allowing for typos, is reported to the model. If the question
  otherwise only matches common words like "fever", nothing is sent, so the answer is a
  clear "not covered".

`python eval/retrieval_probe.py` prints what is retrieved for a fixed question set (no API
calls), which is useful to check the effect of any retrieval change.

## Evidence verification and metadata

- **Every fact is checked against the PDF.** When the graph is built, each extracted fact's
  quoted evidence is matched against the PDF's own text (word order, ignoring spacing), and
  every number in its dose, frequency, duration, branch condition and patient group (e.g.
  referral thresholds like "platelets < 50,000") must appear in the PDF. Thousands
  separators are ignored (10,000 = 10.000 = 10000).
  - *verified*: quote found (≥80% of words, in order) and all numbers present.
  - *partial*: ≥50% found and all numbers present. Kept, and flagged in citations.
  - *unverified*: anything else, e.g. an invented quote or a dose number not in the PDF.
    Dropped by default; set `KGQA_EVIDENCE_POLICY=keep` to keep them flagged instead.
  - If the quote is found on a different page than the model said, the page is corrected.
  - Details per document: `data/processed/evidence_report.json`.
- **Document metadata** (`documents.json`, also stored in `graph.json`): title, specialty,
  ICD-10 code(s), SHA-256 hash, size, PDF creation date, official source URL.
- **Extraction metadata**: model, prompt version, time and the PDF's hash. If a PDF changes,
  `extract` re-extracts it automatically and `build` warns about it.
- **Backups**: every extraction ever produced is copied to
  `backups/extractions/<document>/<time>.json`, including the version a `--force` overwrites.
  `backups/` is git-ignored; copy it somewhere safe, since extractions cost API quota.
- **Citations** show the STW name, specialty and ICD-10 code, the page, the quoted line,
  whether the quote was verified, and a link to the official PDF page.

## Answer format and speed

- **Structured clinical answers:** each answer has a direct summary, a treatment table (drug,
  dose, route, frequency, duration, patient group, when it applies), referral criteria, red
  flags and investigations. Sections only appear when they are relevant.
- **Numbered citations:** every item cites `[1]`, `[2]` and so on. Each source lists the STW
  name, the page and the exact quoted line from the PDF.
- **Speed:** graph retrieval takes about 2 ms; nearly all waiting is the Gemini call. Repeated
  questions are answered instantly from a cache (`data/processed/answer_cache.json`), which
  updates automatically when the graph changes.
- **Graph only:** answers use knowledge-graph facts only. To also give the model raw PDF text
  passages from the matched STWs, set `KGQA_SUPPORTING_PASSAGES=3` in `.env`.

## Evaluate

```powershell
python eval/draft_questions.py --per-doc 4      # the LLM drafts Q&A pairs, all marked needs_review
# Check each question against its PDF, fix it if needed, then delete "needs_review"
python eval/run_eval.py --questions eval/questions.jsonl
```

The evaluation reports (add `--modes kg,baseline` to also score a plain text-search
baseline without the graph, for comparison):
- correctness
- faithfulness and hallucination rate
- citation rate
- source-hit rate
- abstention accuracy on unanswerable questions

Results go to `eval/results/<timestamp>/`.

## Tests

```powershell
pytest -q
```

The tests are offline and use synthetic fixtures. They cover alias merging,
deduplication, intent-ranked retrieval and 2-hop expansion.
