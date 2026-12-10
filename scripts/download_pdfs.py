"""Download STW PDFs listed (one URL per line) in data/stw_urls.txt into data/raw/.

Collect the URLs yourself from the official ICMR STW page, so every document
in the corpus comes from an official source. Lines starting with # are ignored.

Usage: python scripts/download_pdfs.py [--urls data/stw_urls.txt]
"""
from __future__ import annotations

import argparse
import re
import urllib.request
from pathlib import Path
from urllib.parse import unquote, urlparse

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--urls", default="data/stw_urls.txt")
    args = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    urls = [u.strip() for u in Path(args.urls).read_text(encoding="utf-8").splitlines()
            if u.strip() and not u.startswith("#")]
    for url in urls:
        name = re.sub(r"[^\w.\-]+", "_", unquote(Path(urlparse(url).path).name)) or "document.pdf"
        if not name.lower().endswith(".pdf"):
            name += ".pdf"
        dest = RAW / name
        if dest.exists():
            print(f"skip   {name}")
            continue
        req = urllib.request.Request(url, headers={"User-Agent": "kgqa-research-downloader"})
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
        if not data.startswith(b"%PDF"):
            print(f"WARN   {url} did not return a PDF -- skipped")
            continue
        dest.write_bytes(data)
        print(f"saved  {name} ({len(data) // 1024} KB)")


if __name__ == "__main__":
    main()
