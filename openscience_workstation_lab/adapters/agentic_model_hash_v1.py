"""Read-only, streaming SHA256 inventory of the existing Agentic-27B shards."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models/agentic-27b"
OUTPUT = ROOT / "openscience_workstation_lab/inventory/agentic_full_shard_hashes_v1.json"
REVISION = "2173ae2effcf4237ac75bb802ad150fba2e447f2"


def revision(path):
    return (MODEL / ".cache/huggingface/download" / f"{path.name}.metadata").read_text().splitlines()[0]


def stat(path):
    value = path.stat()
    return {"device": value.st_dev, "inode": value.st_ino, "size_bytes": value.st_size,
            "mtime_ns": value.st_mtime_ns}


if __name__ == "__main__":
    if OUTPUT.exists():
        raise RuntimeError("One-shot model inventory already exists")
    controls = {name: (MODEL / name).read_bytes() for name in (
        "model.safetensors.index.json", "config.json", "generation_config.json")}
    shards = sorted(set(json.loads(controls["model.safetensors.index.json"])["weight_map"].values()))
    if len(shards) != 12 or revision(MODEL / "config.json") != REVISION:
        raise RuntimeError("Existing model revision or twelve-shard index differs")
    started = time.monotonic()
    rows = []
    for name in shards:
        path = MODEL / name
        before = stat(path)
        if revision(path) != REVISION:
            raise RuntimeError("Shard metadata revision differs")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(4 * 1024**2), b""):
                digest.update(block)
        if stat(path) != before or revision(path) != REVISION:
            raise RuntimeError("Shard changed while hashing")
        rows.append({"path": str(path.relative_to(ROOT)), "sha256": digest.hexdigest(),
                     "revision_metadata": REVISION, **before})
        print(json.dumps({"completed_shards": len(rows), "total_shards": len(shards),
                          "elapsed_seconds": time.monotonic() - started}), flush=True)
    if any((MODEL / name).read_bytes() != data for name, data in controls.items()):
        raise RuntimeError("Model index/config changed while hashing")
    record = {"schema_version": 1, "observed_utc": datetime.now(timezone.utc).isoformat(),
        "model": "agentic-27b", "revision_metadata": REVISION, "shards": rows,
        "total_weight_file_bytes": sum(row["size_bytes"] for row in rows),
        "index_sha256": hashlib.sha256(controls["model.safetensors.index.json"]).hexdigest(),
        "config_sha256": hashlib.sha256(controls["config.json"]).hexdigest(),
        "generation_config_sha256": hashlib.sha256(controls["generation_config.json"]).hexdigest(),
        "elapsed_seconds": time.monotonic() - started,
        "analysis_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "resources": "One CPU thread; 4 MiB read chunks; no GPU, Docker, model copy or mutation.",
        "overlap": "AGENTICFP8SCREENCHV202 discovery episode active; exclude overlap from an intrinsic performance ranking.",
        "limitation": "Current on-disk byte inventory; does not retroactively prove historical BF16 bytes or resident converted FP8 tensors."}
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("x") as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")
    print(json.dumps({"output": str(OUTPUT), "total_weight_file_bytes": record["total_weight_file_bytes"],
                      "elapsed_seconds": record["elapsed_seconds"]}), flush=True)
