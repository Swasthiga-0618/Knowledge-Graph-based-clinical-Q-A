"""Step 2: extract entities + relations from each STW PDF with the LLM.

The model reads the PDF natively (text + page images), which handles the
flowchart layout of STWs far better than text-only parsing.
"""
from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone

from .config import BACKUP_DIR, EXTRACTIONS_DIR, RAW_DIR, settings
from .ingest import doc_id_for, sha256_file
from . import llm
from .llm import LLMRefusal, QuotaExhausted, parse
from .schema import Extraction

SYSTEM = """You build a clinical knowledge graph from Indian Council of Medical Research (ICMR) \
Standard Treatment Workflows (STWs). Extract ONLY what the document states -- never add \
knowledge from outside the document.

Rules:
- Entities: use generic drug names; put abbreviations (e.g. "ORS", "PCM") in aliases. \
Do not put doses in entity names -- doses go on the TREATED_WITH relation.
- One relation per distinct recommendation. If the same drug has different doses for \
adults vs children, or for different care levels, emit separate relations with the \
right patient_group / care_level.
- Flowchart branches: capture the branch condition in condition_note \
(e.g. "if no improvement in 48 h", "severe dehydration").
- Referral criteria: REFER_TO a CareLevel entity, with the criterion in condition_note.
- Care levels: name CareLevel entities "Primary care", "Secondary care" or \
"Tertiary care"; keep the facility wording (PHC, CHC, DH, Medical College) in care_level.
- Every relation needs `evidence`: a short verbatim snippet (<= 25 words) and the page.
- Every relation's source and target must be names of entities you listed.
"""

EXTRACT_PROMPT_VERSION = "v1"  # bump when SYSTEM or the schema changes


def backup(path) -> None:
    """Keep every extraction ever produced: backups/extractions/<doc_id>/<UTC time>.json."""
    if path.exists():
        d = BACKUP_DIR / "extractions" / path.stem
        d.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        shutil.copy2(path, d / f"{stamp}.json")


def needs_extraction(pdf, out, force: bool) -> str | None:
    """Reason to (re-)extract, or None if the cached extraction is still valid."""
    if force:
        return "forced"
    if not out.exists():
        return "new"
    old = json.loads(out.read_text(encoding="utf-8")).get("sha256")
    if old and old != sha256_file(pdf):
        return "PDF changed"
    return None


def extract_one(pdf_name: str, force: bool = False) -> Extraction | None:
    EXTRACTIONS_DIR.mkdir(parents=True, exist_ok=True)
    pdf = RAW_DIR / pdf_name
    out = EXTRACTIONS_DIR / f"{doc_id_for(pdf.name)}.json"
    reason = needs_extraction(pdf, out, force)
    if reason is None:
        return Extraction.model_validate_json(out.read_text(encoding="utf-8"))
    if reason == "PDF changed":
        print(f"  {pdf.name}: PDF content changed since last extraction -- re-extracting")

    result = parse(
        system=SYSTEM,
        content=[pdf, "Extract the knowledge graph for this STW."],
        output=Extraction,
        effort=settings.extract_effort,
        max_tokens=65536,  # Gemini Flash max; reasoning tokens count toward it
    )
    payload = {"doc_id": doc_id_for(pdf.name), "file": pdf.name, "sha256": sha256_file(pdf),
               "model": llm.last_model_used(), "prompt_version": EXTRACT_PROMPT_VERSION,
               "extracted_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               **result.model_dump()}
    backup(out)  # previous version (if any) is kept before overwriting
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    backup(out)  # and the new one, so backups/ alone can restore everything
    return result


def extract_all(force: bool = False, limit: int | None = None, only: list[str] | None = None) -> None:
    pdfs = sorted(RAW_DIR.glob("*.pdf"))
    if only:  # substrings of file names, e.g. ["fever_in_children", "sepsis"]
        pdfs = [p for p in pdfs if any(o.lower() in p.name.lower() for o in only)]
        if not pdfs:
            raise SystemExit(f"No PDFs in {RAW_DIR} match {only}")
    pdfs = pdfs[:limit]
    for i, pdf in enumerate(pdfs, 1):
        try:
            ex = extract_one(pdf.name, force=force)
            print(f"[{i}/{len(pdfs)}] {pdf.name}: {len(ex.entities)} entities, {len(ex.relations)} relations")
        except QuotaExhausted as e:
            print(f"[{i}/{len(pdfs)}] {pdf.name}: STOPPED -- {e}")
            print("All extraction models are out of free quota for today. Finished PDFs are cached;\n"
                  "re-run `python -m kgqa extract` after the daily reset (midnight Pacific time).")
            return
        except LLMRefusal as e:
            print(f"[{i}/{len(pdfs)}] {pdf.name}: SKIPPED ({e})")
        except Exception as e:  # keep going; one bad PDF shouldn't stop the batch
            print(f"[{i}/{len(pdfs)}] {pdf.name}: ERROR {type(e).__name__}: {e}")


def load_extractions() -> list[dict]:
    if not EXTRACTIONS_DIR.exists():
        return []
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(EXTRACTIONS_DIR.glob("*.json"))]
