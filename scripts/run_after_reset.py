"""Wait for the Gemini free-tier daily reset, then run extraction steps and rebuild the graph.

Usage:
    python scripts/run_after_reset.py              # waits until 00:10 Pacific (next reset)
    python scripts/run_after_reset.py --now        # skip waiting

Each step is retried (every 30 min, up to --attempts times) only while it reports that the
quota is exhausted; steps that succeeded are not repeated, so no quota is wasted.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable

STEPS = [
    ("neonatology PDFs", ["extract", "--only", "neonat", "newborn", "post_asphyxial", "respiratory_distress"]),
    ("redo thin extractions", ["extract", "--only", "fever_in_children", "sepsis_and_septic_shock", "--force"]),
]


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M')}] {msg}", flush=True)


def next_reset() -> datetime:
    pt = ZoneInfo("America/Los_Angeles")
    now = datetime.now(pt)
    target = now.replace(hour=0, minute=10, second=0, microsecond=0)
    return target if now < target else target + timedelta(days=1)


def run(args: list[str]) -> tuple[bool, str]:
    env = {**os.environ, "KGQA_MODEL": os.environ.get("KGQA_MODEL", "gemini-3.8-flash"),
           "PYTHONIOENCODING": "utf-8"}
    p = subprocess.run([PY, "-u", "-m", "kgqa", *args], cwd=ROOT, env=env, capture_output=True,
                       text=True, encoding="utf-8", errors="replace")
    out = p.stdout + p.stderr
    print(out, flush=True)
    return ("STOPPED" not in out and p.returncode == 0), out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--now", action="store_true")
    ap.add_argument("--attempts", type=int, default=6)
    args = ap.parse_args()

    if not args.now:
        target = next_reset()
        log(f"Waiting until {target.astimezone().strftime('%Y-%m-%d %H:%M %Z')} (00:10 Pacific)")
        while datetime.now(target.tzinfo) < target:  # wall-clock check survives PC sleep
            time.sleep(300)

    pending = list(STEPS)
    for attempt in range(1, args.attempts + 1):
        log(f"Attempt {attempt}: {[name for name, _ in pending]}")
        still = []
        for name, cmd in pending:
            ok, _ = run(cmd)
            log(f"{name}: {'done' if ok else 'quota not available yet'}")
            if not ok:
                still.append((name, cmd))
        pending = still
        if not pending:
            break
        if attempt < args.attempts:
            log("Retrying in 30 minutes")
            time.sleep(1800)

    log("Rebuilding graph")
    run(["build"])
    log("FINISHED" + (f" -- still pending: {[n for n, _ in pending]}" if pending else " -- all steps done"))


if __name__ == "__main__":
    main()
