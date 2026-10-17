"""Preserve byte-exact episode evidence in a Git-trackable directory."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks/results"
RECORDS = ROOT / "benchmarks/inference_records"
TASK_IDS = ROOT / "benchmarks/task_ids.json"
MAX_FILE_BYTES = 64 * 1024 * 1024
FILES = (
    "result.json", "trajectory.json", "events.jsonl", "llm_requests.jsonl",
    "provider_calls.jsonl", "model_route.jsonl", "compaction_monitor.jsonl",
    "agent.patch", "workspace.patch", "server_config.json", "intervention.json",
    "context_requests.jsonl", "context_events.jsonl", "context_stats.json",
    "training_calls.jsonl", "sandbox_setup.log", "cli_stderr.log",
    "telemetry_stderr.log", "verification_setup_initial.log",
    "verification_setup.log", "verification_pytest.log",
)


def file_digest(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        with path.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
    return digest.hexdigest()


def retain_episode(run_dir: Path) -> Path | None:
    source = run_dir.resolve()
    paths = [source / name for name in FILES]
    sessions = source / "sessions"
    if sessions.is_dir() and not sessions.is_symlink():
        paths.extend(sessions.rglob("*.jsonl"))
    files = {str(path.relative_to(source)): path
             for path in sorted(paths) if path.is_file() and not path.is_symlink()}
    if not files:
        return None
    try:
        relative = source.relative_to(RESULTS.resolve())
    except ValueError:
        relative = Path("external") / hashlib.sha256(str(source).encode()).hexdigest()[:16]
    hashes = {name: file_digest([path]) for name, path in files.items()}
    snapshot = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    destination = RECORDS / "episodes" / relative / snapshot[:16]
    if destination.exists():
        retained = json.loads((destination / "retention_manifest.json").read_text())
        for name, digest in hashes.items():
            stored = retained["files"][name].get("stored_paths", [name])
            if file_digest([destination / path for path in stored]) != digest:
                raise RuntimeError(f"Retained inference record was modified: {destination / name}")
        return destination
    try:
        record = json.loads(files["result.json"].read_bytes()) if "result.json" in files else {}
    except json.JSONDecodeError:
        record = {}
    if not isinstance(record, dict):
        record = {}
    instance = record.get("instance_id")
    task_ids = json.loads(TASK_IDS.read_text())
    manifest = {
        "source_directory": str(source),
        "snapshot_sha256": snapshot,
        "model": record.get("model"), "harness": record.get("harness"),
        "instance_id": instance,
        "task_number": task_ids.index(instance) + 1 if instance in task_ids else None,
        "started_at": record.get("started_at"), "status": record.get("status"),
        "files": {},
    }
    RECORDS.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".pending-", dir=RECORDS))
    try:
        for name, path in files.items():
            target = temporary / name
            target.parent.mkdir(parents=True, exist_ok=True)
            stored = []
            if path.stat().st_size <= MAX_FILE_BYTES:
                shutil.copyfile(path, target)
                stored.append(name)
            else:
                with path.open("rb") as stream:
                    while chunk := stream.read(MAX_FILE_BYTES):
                        part = target.with_name(target.name + f".part{len(stored):03d}")
                        part.write_bytes(chunk)
                        stored.append(str(part.relative_to(temporary)))
            if file_digest([temporary / p for p in stored]) != hashes[name]:
                raise RuntimeError(f"Inference evidence changed while retaining it: {path}")
            manifest["files"][name] = {"sha256": hashes[name], "bytes": path.stat().st_size,
                                       "stored_paths": stored}
        (temporary / "retention_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary.rename(destination)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", nargs="+", type=Path)
    args = parser.parse_args()
    for directory in args.run_dirs:
        destination = retain_episode(directory)
        if destination is not None:
            print(destination)


if __name__ == "__main__":
    main()
