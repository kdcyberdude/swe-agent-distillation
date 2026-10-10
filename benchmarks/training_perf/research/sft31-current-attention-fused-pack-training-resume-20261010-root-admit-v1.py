"""Freeze reviewed generic one-update learner admission; dispatch is separate."""
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-attention-fused-pack-training-resume-20261010-"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def pin(path):
    return {"path": str(path), "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def main():
    worker = load(HERE / (PREFIX + "worker-v1.py"), "root_generic_Adam1_admission")
    independent_path = HERE / (PREFIX + "learner-independent-review-v1.json")
    independent = worker.read(independent_path)
    worker.require(independent["source_review_passed"] and not independent["blockers"],
                   "Independent source review must pass")
    reviewed = {ref["path"]: ref["sha256"] for ref in independent["reviewed_sources"].values()}
    prep = worker.read(worker.PREP)
    candidate_sha = prep["source_sha256"][str(worker.CANDIDATE)]
    worker.require(worker.sha(worker.CANDIDATE) == candidate_sha,
                   "Same frozen core as actual four operation closures")
    reviewed[str(worker.CANDIDATE)] = candidate_sha
    for name, digest in reviewed.items():
        worker.require(worker.sha(name) == digest, "Independent actual source pin")
    review_path = HERE / (PREFIX + "root-source-review-v1.json")
    review = {"schema": "root_generic_fused_attention_Adam1_source_review_v1",
        "utc": datetime.now(timezone.utc).isoformat(), "source_review_passed": True,
        "all_qualification_held": True, "reviewed_source_sha256": reviewed,
        "independent_review": pin(independent_path), "checks": independent["checks"],
        "scope": "Component precision/source/runtime gates pass; learner fit/counts/finite state and model numerical/quality/gain/sustained evidence remain held.",
        "GPU_calls": 0, "framework_imports": 0}
    worker.write(review_path, review)
    ref = {**pin(review_path), "source_review_passed": True, "all_qualification_held": True,
           "reviewed_source_sha256": review["reviewed_source_sha256"]}
    admitted = {**prep, "default_off": False, "dispatch_allowed": True,
        "hold_reason": "Source admitted for bounded exclusive original Adam1 screen; all learner qualification held.",
        "fused_attention": {**prep["fused_attention"], "root_admitted": True, "source_review_passed": True},
        "root_source_admission": ref,
        "source_sha256": {**prep["source_sha256"], str(worker.PREP): worker.sha(worker.PREP),
                          str(review_path): worker.sha(review_path)}}
    worker.write(worker.AP, admitted)
    checked = worker.admission(worker.AP)
    manifest = {**prep["future_queue_schema"],
                "source_sha256": {**checked["source_sha256"], str(worker.AP): worker.sha(worker.AP)}}
    queue = load(worker.ROOT / "benchmarks/training_perf/gpu_queue.py", "root_generic_queue_validation")
    queue.validate(manifest)
    manifest_path = HERE / (PREFIX + "queue-manifest-v1.json")
    worker.write(manifest_path, manifest)
    receipt = {"schema": "root_generic_fused_attention_actual_CPU_admission_v1",
        "utc": datetime.now(timezone.utc).isoformat(), "passed": True,
        "AP": pin(worker.AP), "MF": pin(manifest_path), "PREP": pin(worker.PREP), "review": pin(review_path),
        "source_files": len(checked["source_sha256"]), "GPU_calls": 0,
        "framework_imports": 0, "qualification": "ALL_LEARNER_HELD"}
    worker.write(HERE / (PREFIX + "root-actual-admission-v1.json"), receipt)
    print(json.dumps(receipt))


if __name__ == "__main__": main()
