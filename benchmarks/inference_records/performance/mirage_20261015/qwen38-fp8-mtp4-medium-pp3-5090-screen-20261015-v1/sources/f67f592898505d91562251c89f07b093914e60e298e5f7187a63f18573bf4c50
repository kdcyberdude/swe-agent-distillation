"""Download and verify the explicitly requested official FP8/MTP checkpoint."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


def validate_config(config):
    quant = config.get("quantization_config", {})
    if (config.get("architectures") != ["Qwen3_5ForConditionalGeneration"]
            or quant.get("quant_method") != "fp8"
            or quant.get("fmt") != "e4m3"
            or quant.get("weight_block_size") != [128, 128]
            or config["text_config"].get("mtp_num_hidden_layers") != 1):
        raise ValueError("The requested official block-FP8 checkpoint with MTP is required")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    if spec["repo"] != "Qwen/Qwen3.8-27B-FP8":
        raise ValueError("Unexpected model repository")
    destination = Path(spec["destination"])
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ["HF_HOME"] = str(destination.parent / "huggingface")
    transport = spec.get("transport", "http")
    if transport not in ("http", "xet"):
        raise ValueError("Unknown checkpoint transport")
    os.environ["HF_HUB_DISABLE_XET"] = "0" if transport == "xet" else "1"
    os.environ["HF_XET_NUM_CONCURRENT_RANGE_GETS"] = "4"
    os.environ["HF_XET_CHUNK_CACHE_SIZE_BYTES"] = "0"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    from huggingface_hub import snapshot_download
    snapshot_download(spec["repo"], revision=spec["revision"], token=False,
                      local_dir=destination, max_workers=2,
                      allow_patterns=[r["name"] for r in spec["files"]])
    validate_config(json.loads((destination / "config.json").read_text()))
    verified = []
    for record in spec["files"]:
        path = destination / record["name"]
        if path.stat().st_size != record["bytes"]:
            raise ValueError(f"Incomplete checkpoint file: {path.name}")
        digest = hashlib.sha256()
        with path.open("rb") as file:
            while chunk := file.read(8 * 1024 * 1024):
                digest.update(chunk)
        actual = digest.hexdigest()
        if record["lfs_sha256"] and actual != record["lfs_sha256"]:
            raise ValueError(f"Checkpoint digest mismatch: {path.name}")
        verified.append({"name": path.name, "bytes": path.stat().st_size, "sha256": actual})
    (args.output / "completion.json").write_text(json.dumps({
        "repo": spec["repo"], "revision": spec["revision"], "destination": str(destination),
        "files": verified, "verified": True,
        "scope": "Original official FP8 and MTP bytes; no checkpoint conversion."}, indent=2) + "\n")


if __name__ == "__main__":
    main()
