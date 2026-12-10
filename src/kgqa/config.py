"""Central settings, read from environment / .env."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
CHUNKS_FILE = PROCESSED_DIR / "chunks.jsonl"
DOCS_FILE = PROCESSED_DIR / "documents.json"
PAGES_FILE = PROCESSED_DIR / "pages.jsonl"
EVIDENCE_REPORT = PROCESSED_DIR / "evidence_report.json"
BACKUP_DIR = ROOT / "backups"
EXTRACTIONS_DIR = PROCESSED_DIR / "extractions"
GRAPH_FILE = PROCESSED_DIR / "graph.json"


PROVIDER = os.getenv("KGQA_LLM_PROVIDER", "gemini").lower()
# Answering + judging provider (default: same as extraction, i.e. Gemini-only).
ANSWER_PROVIDER = os.getenv("KGQA_ANSWER_PROVIDER", PROVIDER).lower()

# Model fallback chains. Free-tier quotas are per model, so when one model's daily
# quota is used up the next one is tried automatically. Override with a
# comma-separated list in KGQA_MODEL / KGQA_ANSWER_MODEL.
DEFAULT_MODELS = {
    "gemini": {
        # Extraction reads flowchart PDFs -> strongest Flash models first.
        "extract": ["gemini-3.8-flash", "gemini-3.7-flash", "gemini-3.6-flash", "gemini-3.5-flash"],
        # Answering/judging is easier -> lighter models first, saving the strong ones.
        "answer": ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.5-flash", "gemini-3.6-flash"],
    },
    "anthropic": {"extract": ["claude-opus-5-5"], "answer": ["claude-opus-5-5"]},
    "groq": {"extract": [], "answer": ["openai/gpt-oss-120b", "llama-3.3-70b-versatile"]},
}


def _model_list(env_var: str, provider: str, task: str) -> tuple[str, ...]:
    raw = os.getenv(env_var, "")
    models = [m.strip() for m in raw.split(",") if m.strip()]
    return tuple(models or DEFAULT_MODELS.get(provider, {}).get(task, []))


@dataclass(frozen=True)
class Settings:
    provider: str = PROVIDER                      # extraction provider
    models: tuple = _model_list("KGQA_MODEL", PROVIDER, "extract")
    answer_provider: str = ANSWER_PROVIDER        # answering + judging provider
    answer_models: tuple = _model_list("KGQA_ANSWER_MODEL", ANSWER_PROVIDER, "answer")
    max_facts: int = int(os.getenv("KGQA_MAX_FACTS", "40"))
    # Answers come from knowledge-graph facts only. Set >0 to also add that many raw PDF
    # text passages from the matched STWs as extra context.
    supporting_passages: int = int(os.getenv("KGQA_SUPPORTING_PASSAGES", "0"))
    # Facts whose evidence can't be found in the PDF: "drop" (default) or "keep" (flagged).
    evidence_policy: str = os.getenv("KGQA_EVIDENCE_POLICY", "drop").lower()
    extract_effort: str = os.getenv("KGQA_EXTRACT_EFFORT", "high")
    answer_effort: str = os.getenv("KGQA_ANSWER_EFFORT", "low")
    judge_effort: str = os.getenv("KGQA_JUDGE_EFFORT", "low")
    graph_backend: str = os.getenv("KGQA_GRAPH_BACKEND", "networkx")
    neo4j_uri: str = os.getenv("NEO4J_URI", "")
    neo4j_user: str = os.getenv("NEO4J_USER", "neo4j")
    neo4j_password: str = os.getenv("NEO4J_PASSWORD", "")

    @property
    def model(self) -> str:
        return self.models[0] if self.models else ""

    @property
    def answer_model(self) -> str:
        return self.answer_models[0] if self.answer_models else ""


settings = Settings()
