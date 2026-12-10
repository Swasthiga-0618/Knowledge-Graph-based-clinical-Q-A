"""Step 1: index the STW PDFs -- page text, text chunks and document metadata.

Outputs (data/processed/):
  documents.json  one record per PDF: title, specialty, ICD-10 codes, SHA-256, size,
                  PDF creation date, source URL, pages, ingest time
  pages.jsonl     full normalised text of every page (used to verify extracted evidence)
  chunks.jsonl    page text split into <= max_chars pieces (plain-RAG baseline and
                  supporting passages at answer time)

The graph itself is built from the PDFs directly by the LLM (see extract.py), because
STWs are flowcharts and plain text extraction scrambles their layout.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import pymupdf as fitz

from .config import CHUNKS_FILE, DOCS_FILE, PAGES_FILE, PROCESSED_DIR, RAW_DIR, ROOT

SPECIALTIES = {"paediatrics", "pulmonology", "psychiatry", "neurology", "ent", "dermatology",
               "gastroenterology", "nephrology", "urology", "oncology", "ophthalmology", "orthopaedics"}
ICD_RE = re.compile(r"ICD[\s\-–:]*10[\s\-–:]*([A-Z]\d{2}(?:\.\d+)?(?:\s*[-–]\s*[A-Z]?\d{2}(?:\.\d+)?)?)")


def doc_id_for(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower().rsplit(".", 1)[0]).strip("-")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def title_and_specialty(file: str) -> tuple[str, str | None]:
    """'1725952338_paediatrics_diarrhea.pdf' -> ('Diarrhea', 'Paediatrics')."""
    stem = re.sub(r"^\d+_(\d+_)?", "", file.rsplit(".", 1)[0])
    parts = [p for p in stem.split("_") if p]
    spec = parts.pop(0) if parts and parts[0].lower() in SPECIALTIES and len(parts) > 1 else None
    if spec is None and any(p.lower().startswith(("neonat", "newborn")) for p in parts):
        spec = "neonatology"
    return (" ".join(parts).strip().title() or stem), (spec.title() if spec else None)


def _source_urls() -> dict[str, str]:
    f = ROOT / "data" / "stw_urls.txt"
    if not f.exists():
        return {}
    urls = [u.strip() for u in f.read_text(encoding="utf-8").splitlines() if u.strip() and not u.startswith("#")]
    return {u.rsplit("/", 1)[-1]: u for u in urls}


def _pdf_date(meta: dict) -> str | None:
    m = re.match(r"D:(\d{4})(\d{2})(\d{2})", meta.get("creationDate") or "")
    return f"{m.group(1)}-{m.group(2)}-{m.group(3)}" if m else None


def page_text(page) -> str:
    # NFKC turns PDF ligatures (e.g. U+FB02 "fl") into plain letters so search matches.
    return re.sub(r"[ \t]+", " ", unicodedata.normalize("NFKC", page.get_text("text"))).strip()


def ingest(max_chars: int = 1500) -> tuple[int, int]:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    pdfs = sorted(RAW_DIR.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"No PDFs found in {RAW_DIR}. Add ICMR STW PDFs there first.")

    urls = _source_urls()
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    docs, n_chunks = {}, 0
    with CHUNKS_FILE.open("w", encoding="utf-8") as out, PAGES_FILE.open("w", encoding="utf-8") as pages_out:
        for pdf in pdfs:
            did = doc_id_for(pdf.name)
            title, spec = title_and_specialty(pdf.name)
            with fitz.open(pdf) as d:
                texts = [page_text(p) for p in d]
                docs[did] = {
                    "doc_id": did, "file": pdf.name, "title": title, "specialty": spec,
                    "icd10": sorted(set(ICD_RE.findall(" ".join(texts)))),
                    "pages": d.page_count, "size_bytes": pdf.stat().st_size,
                    "sha256": sha256_file(pdf), "pdf_created": _pdf_date(d.metadata),
                    "source_url": urls.get(pdf.name), "ingested_at": now,
                }
            for pno, text in enumerate(texts, start=1):
                pages_out.write(json.dumps({"doc_id": did, "file": pdf.name, "page": pno, "text": text},
                                           ensure_ascii=False) + "\n")
                for i in range(0, len(text), max_chars):
                    piece = text[i : i + max_chars].strip()
                    if len(piece) < 40:
                        continue
                    out.write(json.dumps({
                        "chunk_id": f"{did}#p{pno}-{i // max_chars}",
                        "doc_id": did, "file": pdf.name, "page": pno, "text": piece,
                    }, ensure_ascii=False) + "\n")
                    n_chunks += 1
    DOCS_FILE.write_text(json.dumps(docs, indent=2, ensure_ascii=False), encoding="utf-8")
    return len(docs), n_chunks


def _jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_chunks() -> list[dict]:
    return _jsonl(CHUNKS_FILE)


def load_pages() -> dict[tuple[str, int], str]:
    """(doc_id, page) -> full page text."""
    return {(p["doc_id"], p["page"]): p["text"] for p in _jsonl(PAGES_FILE)}


def load_documents() -> dict[str, dict]:
    return json.loads(DOCS_FILE.read_text(encoding="utf-8")) if DOCS_FILE.exists() else {}
