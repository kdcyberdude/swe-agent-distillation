"""Shared by the validator and run.py: where external-task environments live and how an actor is mounted."""
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ENV = Path('/alex/gemma_swe_artifacts/opd_tasks_20261125/env')
RUNTIME = ENV / 'runtime'
TASKS = ENV / 'tasks'
STATUS = ENV / 'status.jsonl'


def bundle_mounts(runtime=RUNTIME, task_env=HERE):
    """The ADK runtime bundle (bundle.py) and this directory, read-only, at the paths the harness expects."""
    return ['-v', f'{runtime}/adk:/opt/adk:ro', '-v', f'{runtime}/python:/opt/adk-python:ro',
            '-v', f'{runtime}/wheelhouse:/wheelhouse:ro', '-v', f'{task_env}:/task_env:ro']


def latest_status(path=STATUS):
    """instance_id -> its newest status row (the file is append-only, one row per attempt)."""
    rows = {}
    if Path(path).exists():
        for line in Path(path).read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                rows[row['instance_id']] = row
    return rows


def image_id(ref):
    """Local image id of a reference, or None when it is not present."""
    result = subprocess.run(['docker', 'image', 'inspect', '-f', '{{.Id}}', ref], capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def pull(ref, timeout=3600):
    """(ok, message). A pinned reference (repo@sha256:...) pulls exactly the validated image."""
    try:
        result = subprocess.run(['docker', 'pull', '-q', ref], capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return False, f'pull timed out after {timeout}s'
    return result.returncode == 0, (result.stderr or result.stdout).strip()[-300:]


def pinned(row):
    """The digest-pinned reference of a validated task image."""
    return row.get('actor_image') or row['image']
