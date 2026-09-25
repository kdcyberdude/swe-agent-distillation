"""Publish a report snapshot only after all local model runs finish."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from analyze import HARNESSES, MODELS, RESULTS
from run_one import ROOT


REPORTS = ROOT / "reports"
STATUS = RESULTS / "finalizer_status.json"
TASK_IDS = [json.loads(line)["instance_id"] for line in (ROOT / "data/tasks.jsonl").open()]
EXPECTED = len(MODELS) * len(HARNESSES) * len(TASK_IDS)


def note(stage: str, **extra: object) -> None:
    record = {"updated_at": datetime.now(timezone.utc).isoformat(), "stage": stage, **extra}
    STATUS.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record), flush=True)


def controller_stage(group: str) -> str:
    path = RESULTS / f"controller_{group}.json"
    try:
        return json.loads(path.read_text()).get("stage", "unknown")
    except (OSError, json.JSONDecodeError):
        return "unknown"


def completed() -> int:
    total = 0
    for model in MODELS:
        for harness in HARNESSES:
            for task in TASK_IDS:
                path = RESULTS / model / harness / task / "result.json"
                try:
                    total += json.loads(path.read_text()).get("status") == "complete"
                except (OSError, json.JSONDecodeError):
                    pass
    return total


def run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
    return subprocess.run(argv, cwd=ROOT, text=True, check=True, **kwargs)


def publish() -> None:
    for model in MODELS:
        run([sys.executable, str(ROOT / "benchmarks/reconcile_usage.py"), "--model", model])
    run([sys.executable, str(ROOT / "benchmarks/analyze.py")])
    run([sys.executable, str(ROOT / "benchmarks/final_report.py")])
    REPORTS.mkdir(exist_ok=True)
    files = [("analysis.csv", "analysis.csv"), ("analysis.md", "analysis.md"),
             ("final_report.md", "final_report.md")]
    for source, target in files:
        shutil.copy2(RESULTS / source, REPORTS / target)
    paths = [str(REPORTS / target) for _, target in files]
    run(["git", "add", "--", *paths])
    diff = subprocess.run(["git", "diff", "--cached", "--quiet", "--", *paths], cwd=ROOT)
    if diff.returncode == 1:
        run(["git", "commit", "-m", "Publish complete local agent analysis", "--", *paths])
    elif diff.returncode != 0:
        raise RuntimeError(f"git diff --cached exited {diff.returncode}")
    token = os.environ.get("BITBUCKET_API_TOKEN")
    if not token:
        note("committed_locally", completed=EXPECTED, commit=run(["git", "rev-parse", "HEAD"], capture_output=True).stdout.strip())
        return
    descriptor, askpass = tempfile.mkstemp(prefix="gemma-bitbucket-askpass-")
    try:
        os.fchmod(descriptor, 0o700)
        with os.fdopen(descriptor, "w") as file:
            file.write('#!/bin/sh\nprintf \'%s\\n\' "$BITBUCKET_API_TOKEN"\n')
        env = os.environ.copy()
        env.update(GIT_ASKPASS=askpass, GIT_TERMINAL_PROMPT="0")
        run(["git", "push", "origin", "main"], env=env)
    finally:
        Path(askpass).unlink(missing_ok=True)
    note("published", completed=EXPECTED,
         commit=run(["git", "rev-parse", "HEAD"], capture_output=True).stdout.strip())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait", action="store_true", help="Poll controllers until the full matrix completes")
    args = parser.parse_args()
    try:
        while True:
            stages = {group: controller_stage(group) for group in ("5090", "4090")}
            if all(stage == "finished" for stage in stages.values()):
                count = completed()
                if count != EXPECTED:
                    raise RuntimeError(f"Controllers finished with {count}/{EXPECTED} complete results")
                note("generating_report", completed=count)
                publish()
                return
            note("waiting" if "needs_attention" not in stages.values() else "needs_attention",
                 controllers=stages, completed=completed())
            if not args.wait:
                return
            time.sleep(300)
    except Exception as exc:
        note("error", error=repr(exc))
        raise


if __name__ == "__main__":
    main()
