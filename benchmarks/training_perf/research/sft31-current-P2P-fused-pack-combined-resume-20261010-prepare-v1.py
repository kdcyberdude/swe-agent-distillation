"""Selective CPU metadata composition; full fresh source admission belongs to root."""
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import sys

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-P2P-fused-pack-combined-resume-20261010-"
GF = "sft31-current-attention-fused-pack-training-resume-20261010-"
P2 = "sft31-current-P2P-two-buffer-prefetch-resume-20261010-"
READ_BYTES = 0


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def pin(path):
    global READ_BYTES
    path = Path(path).resolve(); raw = path.read_bytes(); READ_BYTES += len(raw)
    if READ_BYTES > 25*2**20 or len(raw) > 16*2**20:
        raise ValueError("25MiB selective source/metadata cap")
    return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def pinned(name, digest):
    ref = pin(HERE/name)
    if ref["sha256"] != digest: raise ValueError("Frozen prerequisite digest")
    return ref


def main():
    if os.sched_getaffinity(0) != {45} or os.environ.get("CUDA_VISIBLE_DEVICES") != "" or any(
            os.environ.get(k) != "1" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")):
        raise ValueError("CPU45/math1/emptyCUDA source preparation")
    resource.setrlimit(resource.RLIMIT_AS, (4*2**30,)*2); signal.alarm(120)
    worker = load(HERE/(PREFIX+"worker-v1.py"), "held_combined_preparation_worker")
    controller = load(HERE/(PREFIX+"controller-v1.py"), "held_combined_preparation_controller")
    refs = {
        "GF_runtime": pinned(GF+"learner-runtime-readout-v1.json", "6e9989c2ed8f29ee88e2611cfab0916d46c35dc2b91030b0e8a288bef691f004"),
        "GF_finite": pinned(GF+"learner-finite-readout-v1.json", "cea39454f190be44dfe7c93e0812bdbab37991d972c05ac6deb7157a71e29d7e"),
        "P2_runtime": pinned(P2+"actual-readout-v5.json", "2ccfdfe5190d3ae9eaa293dc06b109248ffa3fef95bf4ce912d74bb6ab187a21"),
        "P2_finite_export_failure": pinned(P2+"finite-readout-v5.json", "f8867e26cbd659b6c473d9869952fb69886df92aad4970a17074b20b5f868426"),
        "CPU_composition_proof": pin(HERE/(PREFIX+"proof-v1.json"))}
    runtime = json.loads(Path(refs["GF_runtime"]["path"]).read_text())
    p2runtime = json.loads(Path(refs["P2_runtime"]["path"]).read_text())
    gfap = runtime["source_archive_closure"]["AP"]
    p2ap = p2runtime["source_archive_closure"]["AP"]
    for ref in (gfap, p2ap):
        worker.require(pin(ref["path"])["sha256"] == ref["sha256"], "Closed actual component AP")
    earned = json.loads(Path(gfap["path"]).read_text())
    prefetch = json.loads(Path(p2ap["path"]).read_text())
    worker.combined_prerequisites({"combined_prerequisites": refs})
    sources = dict(earned["source_sha256"])
    for path, digest in prefetch["source_sha256"].items():
        worker.require(path not in sources or sources[path] == digest, "No inherited source pin collision")
        sources[path] = digest
    files = [Path(__file__).resolve(), worker.ENTRY, HERE/(PREFIX+"controller-v1.py"),
        HERE/(PREFIX+"proof-v1.py"), HERE/(PREFIX+"guide-v1.md"),
        Path(gfap["path"]), Path(p2ap["path"]), *[Path(ref["path"]) for ref in refs.values()]]
    for path in files:
        ref = pin(path)
        worker.require(str(path) not in sources or sources[str(path)] == ref["sha256"], "No new pin overwrite")
        sources[str(path)] = ref["sha256"]
    command = [str(worker.ROOT/"benchmarks/.venv/bin/python"), str(HERE/(PREFIX+"controller-v1.py")),
        "--run", "--plan", str(worker.AP), "--output", "{output}"]
    decision = "Verify combined forward two-buffer raw prefetch and earned generic fused packing in original warm/reset/batch0/Adam1, all-rank order/counts/restoration and finite optimizer state before performance or sustained promotion."
    plan = {**earned, "schema": "held_P2P_fused_pack_combined_Adam1_v1",
        "prepared_utc": datetime.now(timezone.utc).isoformat(), "default_off": True, "dispatch_allowed": False,
        "job_label": "sft31_current_P2P_fused_pack_combined_Adam1_resume_20261010_v1",
        "decision": decision, "scope": "One original batch0 Adam1 after separate warm/reset; combined storage/launch-only composition. Forward prefetch only, all original joins and arithmetic retained.",
        "hold_reason": "Combined runtime/fit/finite unmeasured; fresh root full-source review/admission and exclusive six-card leases required.",
        "source_sha256": sources, "raw_resident": prefetch["raw_resident"],
        "two_buffer_prefetch": {**prefetch["two_buffer_prefetch"], "root_admitted": False, "source_review_passed": False},
        "prefetch_prerequisites": prefetch["prefetch_prerequisites"],
        "fused_attention": {**earned["fused_attention"], "root_admitted": False, "source_review_passed": False},
        "combined_prerequisites": refs,
        "root_binding": {"AP_path": str(worker.AP), "MF_path": str(HERE/(PREFIX+"queue-manifest-v1.json")),
            "source_closure": "AP=PREP.source_sha256+PREP+rootreview; MF=AP.source_sha256+AP"},
        "held_commands": {"controller": command},
        "source_preparation_verification": {"framework_imports": 0, "GPU_calls": 0,
            "new_run_entry": str(worker.run.__globals__["ENTRY"]), "P2_binding": str(worker.base.worker.worker.BINDING),
            "GF_installer": str(worker.base.raw.STRICT_HELPER),
            "admission_source_sha256": hashlib.sha256(worker.admission_source().encode()).hexdigest(),
            "controller_source_sha256": hashlib.sha256(controller.controller_source().encode()).hexdigest(),
            "inherited_resource_limits_preserved": True, "inherited_entire_registry_rehashed": False,
            "fresh_entire_registry_validation_required_at_root_admission": True,
            "P2_detailed_tensor_export_closure_held": True}}
    plan.pop("root_source_admission")
    plan["future_queue_schema"] = {**earned["future_queue_schema"], "command": command,
        "label": plan["job_label"], "decision": decision}
    worker.require(worker.PREP.exists() is False and not any(n in sys.modules for n in ("torch", "triton", "numpy")),
        "Immutable held output and no framework")
    worker.write(worker.PREP, plan); signal.alarm(0)
    print(json.dumps({"held_packet": pin(worker.PREP), "source_files": len(sources),
        "selective_pin_read_bytes": READ_BYTES, "inherited_registry_logical_size_bytes": sum(Path(p).stat().st_size for p in sources),
        "default_off": True, "dispatch_allowed": False, "framework_imports": 0, "GPU_calls": 0}))


if __name__ == "__main__": main()
