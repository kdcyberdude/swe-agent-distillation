"""Verify retained completed SFT measurements when parent teardown timed out.

Keeps the failed parent receipt intact. Does not admit partial updates, partial
scoring, resource violations, or missing/truncated exports.
"""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path

import analyze_sft_quality_pair_v2 as reader

WORKER_SHA = "cf3e42bef594938fd104645cf31c4993a28a2aea435dcdf9073bbbf36ea53746"


def tensor_extent(path):
    header, offset = reader.safetensors_header(path)
    cursor = 0
    widths = {"BF16": 2, "F32": 4, "F64": 8, "I64": 8}
    for value in sorted(header.values(), key=lambda row: row["data_offsets"]):
        start, end = value["data_offsets"]
        if start != cursor or end-start != math.prod(value["shape"])*widths[value["dtype"]]:
            raise ValueError("Invalid tensor coverage")
        cursor = end
    if path.stat().st_size != offset+cursor:
        raise ValueError("Truncated or extra tensor bytes")


def audit(path):
    item = reader.load_job(path)
    receipt, result = item["receipt"], item["result"]
    if receipt.get("reason") != "timeout" or not receipt.get("timed_out") or receipt.get("resource_violation"):
        raise ValueError("Only a plain parent timeout can use retained-output admission")
    if result is None or result["source_sha256"] != WORKER_SHA or result["model"] != "31b" or result["world_size"] != 6 or result["diagnostic_timing"]:
        raise ValueError("Expected sealed six-rank31B SFT worker")
    if item["launch"]["source_sha256"] != item["job"]["source_sha256"] or item["job"]["gpus"] != list(range(6)):
        raise ValueError("Dispatch pins or GPU scope differs")
    worker_pins = [digest for name,digest in item["job"]["source_sha256"].items() if name.endswith("/training_perf/sft.py")]
    if worker_pins != [WORKER_SHA]:
        raise ValueError("Worker publication-order contract changed")
    reader.derive_protocol(item)
    reader.verify_quality(item["quality"])
    if item["quality"] != result["heldout_quality"] or set(item["quality"]) != {"initial", "update6"}:
        raise ValueError("Final native quality scoring incomplete")
    exports = reader.verify_export(item)
    files = [path/name for name in ["job.json", "launch.json", "receipt.json", "log.txt",
        "worker/result.json", "worker/quality.json", "worker/adapters.full.safetensors"]]
    for rank, observed in enumerate(result["per_rank"]):
        rank_file = path/f"worker/rank{rank}.json"
        if reader.read(rank_file) != {"rank": rank, "rows": observed["rows"]}:
            raise ValueError("Rank result disagrees with all-rank aggregate")
        files += [path/f"worker/rank{rank}{suffix}" for suffix in [".json",
            ".training-state.json", ".training-state.safetensors", ".gradients.safetensors"]]
    for file in files:
        if file.suffix == ".safetensors":
            tensor_extent(file)
    finished_ns = int(datetime.fromisoformat(receipt["finished_utc"]).timestamp()*1e9)
    output_files = [file for file in files if file.parent == path/"worker"]
    if any(file.stat().st_mtime_ns >= finished_ns for file in output_files):
        raise ValueError("Outputs were not all retained before the terminal receipt")
    return {"schema": "completed_sft_output_admission_v1", "status": "COMPLETE_MEASURED_OUTPUTS_PARENT_TEARDOWN_TIMEOUT",
        "utc": datetime.now(timezone.utc).isoformat(), "job": str(path), "receipt": receipt,
        "process_completed_normally": False, "worker_source_sha256": WORKER_SHA,
        "scope": "Six-update training loop, initial/final heldoutNLL, local adapter/Adamstep6 and fulladapter export only. Parent teardown failed; no complete-process/pipeline-energy claim.",
        "publication_order": "Pinned worker retains local measured rows, finishes native scoring, exports finite states, all-gathers completed rank reports, and writes aggregate result before destroy_process_group. All publication artifacts independently verified.",
        "export_proofs": exports,
        "files_sha256": {str(file): reader.sha(file) for file in files},
        "source_sha256": {str(Path(__file__).resolve()): reader.sha(Path(__file__)), str(Path(reader.__file__).resolve()): reader.sha(Path(reader.__file__))}}


def admissible(item, proof_path):
    proof = reader.read(proof_path)
    receipt, path = item["receipt"], item["path"]
    if (receipt.get("reason") != "timeout" or not receipt.get("timed_out") or receipt.get("resource_violation")
            or proof.get("schema") != "completed_sft_output_admission_v1"
            or proof.get("worker_source_sha256") != WORKER_SHA or proof.get("process_completed_normally") is not False
            or proof.get("status") != "COMPLETE_MEASURED_OUTPUTS_PARENT_TEARDOWN_TIMEOUT"
            or proof.get("job") != str(path) or proof.get("receipt") != receipt):
        return False
    required = {str(path/name) for name in ["job.json", "launch.json", "receipt.json", "log.txt",
        "worker/result.json", "worker/quality.json", "worker/adapters.full.safetensors"]}
    required |= {str(path/f"worker/rank{rank}{suffix}") for rank in range(6)
        for suffix in [".json", ".training-state.json", ".training-state.safetensors", ".gradients.safetensors"]}
    sources = {str(Path(__file__).resolve()), str(Path(reader.__file__).resolve())}
    if set(proof.get("files_sha256", {})) != required or set(proof.get("source_sha256", {})) != sources:
        return False
    if any(reader.sha(Path(path)) != digest for path,digest in {**proof["files_sha256"], **proof["source_sha256"]}.items()):
        raise ValueError("Retained-output admission evidence changed")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    proof = audit(args.job.resolve())
    with args.output.open("x") as stream:
        json.dump(proof, stream, indent=2); stream.write("\n")
    print(json.dumps({"output": str(args.output), "status": proof["status"], "sha256": reader.sha(args.output)}))


if __name__ == "__main__":
    main()
