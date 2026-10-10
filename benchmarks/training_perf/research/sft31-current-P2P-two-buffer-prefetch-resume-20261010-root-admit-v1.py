"""Freeze reviewed one-update prefetch admission; queue dispatch is separate."""
import hashlib
import importlib.util
import json
from pathlib import Path
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-P2P-two-buffer-prefetch-resume-20261010-"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pin(path):
    return {"path": str(path), "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def main():
    worker = load(HERE / (PREFIX + "worker-v1.py"), "root_prefetch_admission")
    review_path = HERE / (PREFIX + "independent-review-v1.json")
    independent = worker.read(review_path)
    worker.require(independent["source_review_passed"] and not independent["blockers"],
                   "Independent source review must pass")
    for name, digest in independent["reviewed_source_sha256"].items():
        worker.require(worker.sha(name) == digest, "Independent exact source pin")
    review_path_root = HERE / (PREFIX + "root-source-review-v1.json")
    review = {"schema": "root_P2P_forward_prefetch_source_admission_v1",
              "utc": datetime.now(timezone.utc).isoformat(),
              "source_review_passed": True, "all_qualification_held": True,
              "reviewed_source_sha256": independent["reviewed_source_sha256"],
              "independent_review": pin(review_path),
              "scope": "Exact source and reused CPU proof only; actual CUDA ordering, bytes, fit, finite learner, quality and gain remain unproven.",
              "checks": independent["checks"], "GPU_calls": 0, "framework_imports": 0}
    worker.write(review_path_root, review)
    prep = worker.read(worker.PREP)
    review_ref = {**pin(review_path_root),
                  "source_review_passed": True, "all_qualification_held": True,
                  "reviewed_source_sha256": review["reviewed_source_sha256"]}
    admitted = {**prep, "default_off": False, "dispatch_allowed": True,
                "hold_reason": "Root source admitted for bounded exclusive correctness screen; all qualification remains held.",
                "two_buffer_prefetch": {**prep["two_buffer_prefetch"],
                                        "root_admitted": True, "source_review_passed": True},
                "root_source_admission": review_ref,
                "source_sha256": {**prep["source_sha256"], str(worker.PREP): worker.sha(worker.PREP),
                                   str(review_path_root): worker.sha(review_path_root)}}
    worker.write(worker.AP, admitted)
    checked = worker.admission(worker.AP)
    manifest = {**prep["future_queue_schema"],
                "source_sha256": {**checked["source_sha256"], str(worker.AP): worker.sha(worker.AP)}}
    queue = load(worker.ROOT / "benchmarks/training_perf/gpu_queue.py", "root_prefetch_queue_validate")
    queue.validate(manifest)
    manifest_path = HERE / (PREFIX + "queue-manifest-v1.json")
    worker.write(manifest_path, manifest)
    receipt = {"schema": "root_P2P_forward_prefetch_actual_CPU_admission_v1",
               "utc": datetime.now(timezone.utc).isoformat(), "passed": True,
               "AP": pin(worker.AP), "MF": pin(manifest_path), "PREP": pin(worker.PREP),
               "review": pin(review_path_root), "source_files": len(checked["source_sha256"]),
               "GPU_calls": 0, "framework_imports": 0, "qualification": "ALL_HELD"}
    worker.write(HERE / (PREFIX + "root-actual-admission-v1.json"), receipt)
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
