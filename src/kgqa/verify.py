"""Evidence verification: is each extracted fact actually written in the source PDF?

For every relation the LLM extracted we check two things against the PDF's own text
(data/processed/pages.jsonl, produced by `ingest`):

1. Quote match -- what fraction of the evidence quote's words appear in the PDF *in the
   same order* (SequenceMatcher over word sequences). Flowchart text is often broken into
   boxes, so a quote rarely matches character-for-character; ordered word coverage is
   robust to that while still catching invented quotes.
2. Numbers -- every number in the dose / frequency / duration fields, and in the branch
   condition and patient group (referral thresholds such as "Na > 145", "platelets < 50,000",
   "infants < 4 months"), must occur somewhere in the PDF. This catches the most dangerous
   errors: a wrong dose or a wrong threshold. Thousands separators are ignored, so "10,000",
   "10.000" and "10000" are the same number.

Status:
  verified    quote >= 0.8 and all numbers found
  partial     quote >= 0.5 and all numbers found   (kept, flagged)
  unverified  anything else, including an empty quote (dropped by default)
  unchecked   no page text available for this document
"""
from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher

VERIFIED, PARTIAL = 0.8, 0.5
NUM_FIELDS = ("dose", "frequency", "duration", "condition_note", "patient_group")


def _clean(s: str) -> str:
    return unicodedata.normalize("NFKC", s or "").lower().replace("µ", "u").replace("μ", "u")


def words(s: str) -> list[str]:
    # "75ml" / "4hour" -> "75 ml" / "4 hour", so spacing differences don't matter.
    return re.findall(r"[a-z]+|\d+", _clean(s))


_THOUSANDS = re.compile(r"(?<![\d.,])([1-9]\d{0,2})(?:[,.] ?(\d{3}))+(?![\d])")


def _join_thousands(m: re.Match) -> str:
    return re.sub(r"[,. ]", "", m.group(0))


def numbers(s: str) -> set[str]:
    # "50,000" / "10.000" / "1,00,000" style separators -> plain digits (decimals like 0.125 kept)
    text = re.sub(r"(?<![\d,])(\d{1,2})((?:,\d{2})+),(\d{3})(?![\d,])",   # Indian lakh grouping
                  lambda m: m.group(0).replace(",", ""), _clean(s))
    text = _THOUSANDS.sub(_join_thousands, text)
    return set(re.findall(r"\d+(?:\.\d+)?", text))


class DocText:
    """Word sequence and number set for one document, plus per-page word sequences."""

    def __init__(self, pages: dict[int, str]):
        self.pages = {p: words(t) for p, t in pages.items()}
        self.all = [w for p in sorted(self.pages) for w in self.pages[p]]
        self.nums = set().union(*(numbers(t) for t in pages.values())) if pages else set()


def quote_score(quote: list[str], text: list[str]) -> float:
    if not quote:
        return 0.0
    sm = SequenceMatcher(None, quote, text, autojunk=False)
    return sum(b.size for b in sm.get_matching_blocks()) / len(quote)


def check(rel: dict, doc: DocText | None) -> dict:
    """Returns {"status", "score", "missing_numbers", "found_page"} for one relation."""
    if doc is None or not doc.all:
        return {"status": "unchecked", "score": None, "missing_numbers": [], "found_page": None}
    q = words(rel.get("evidence") or "")
    score = quote_score(q, doc.all)
    # Which page does the quote best match? (corrects a wrong page number from the LLM)
    found_page = max(doc.pages, key=lambda p: quote_score(q, doc.pages[p])) if q and len(doc.pages) > 1 \
        else (next(iter(doc.pages)) if doc.pages else None)
    missing = sorted(numbers(" ".join(str(rel.get(f) or "") for f in NUM_FIELDS)) - doc.nums)
    if score >= VERIFIED and not missing:
        status = "verified"
    elif score >= PARTIAL and not missing:
        status = "partial"
    else:
        status = "unverified"
    return {"status": status, "score": round(score, 3), "missing_numbers": missing, "found_page": found_page}


def doc_texts(pages: dict[tuple[str, int], str]) -> dict[str, DocText]:
    by_doc: dict[str, dict[int, str]] = {}
    for (doc_id, page), text in pages.items():
        by_doc.setdefault(doc_id, {})[page] = text
    return {d: DocText(p) for d, p in by_doc.items()}
