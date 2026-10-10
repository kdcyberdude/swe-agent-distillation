"""CPU-only held original Adam1 packet; no preparation dispatch authority."""
import ast
from datetime import datetime, timezone
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-attention-fused-pack-training-resume-20261010-"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def pin(path):
    path = Path(path).resolve()
    return {"path": str(path), "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def main():
    worker = load(HERE / (PREFIX + "worker-v1.py"), "held_generic_Adam1_preparation")
    controller = load(HERE / (PREFIX + "controller-v1.py"), "held_generic_controller_preparation")
    pristine = load(worker.PRIOR, "pristine_centered_admission_for_generic_preparation")
    earned = pristine.admission(pristine.AP)
    prerequisites = {"actual_four_operation_readout": pin(HERE / (PREFIX + "operation-actual-readout-v1.json")),
                     "CPU_core_proof": pin(HERE / (PREFIX + "proof-v1.json"))}
    screen = worker.read(prerequisites["actual_four_operation_readout"]["path"])
    worker.require(screen["passed"] is True and screen["operation_precision_screen_passed"] is True,
                   "Four actual operation closures precede held learner preparation")
    files = [Path(__file__).resolve(), worker.ENTRY, HERE / (PREFIX + "controller-v1.py"),
             worker.INSTALLER, worker.CANDIDATE, HERE / (PREFIX + "proof-v1.py"),
             HERE / (PREFIX + "guide-v1.md"), pristine.AP]
    files += [Path(ref["path"]) for ref in prerequisites.values()]
    # Reuse the four actual component source closures; they include the exact
    # arithmetic, scoped-fill and compiler dependencies without tensor payloads.
    operation_pins = {}
    for scope in ("local", "global"):
        for card in (0, 3):
            operation_ap = HERE / (PREFIX + f"operation-{scope}-admitted-runner-gpu{card}-v1.json")
            files.append(operation_ap)
            operation_pins.update(worker.read(operation_ap)["source_sha256"])
    pins = {ref["path"]: ref["sha256"] for ref in map(pin, files)}
    worker.require(all(path not in earned["source_sha256"] or earned["source_sha256"][path] == digest
                       for path, digest in pins.items()), "No inherited pin overwrite")
    for path, digest in operation_pins.items():
        worker.require(path not in earned["source_sha256"] or earned["source_sha256"][path] == digest,
                       "No inherited operation pin overwrite")
    source_map = {**earned["source_sha256"], **operation_pins, **pins}
    for path, digest in source_map.items():
        worker.require(worker.sha(path) == digest, "Fresh entire source closure")
    outer = worker.raw_outer_source(inspect.getsource(worker.original.run))
    main_route = worker.route_main_source(inspect.getsource(worker.original.load_prior().main))
    controller_body = controller.controller_source()
    for source in (outer, main_route, controller_body): ast.parse(source)
    worker.require(worker.base.raw.STRICT_HELPER == worker.INSTALLER
                   and not any(name in sys.modules for name in ("torch", "triton", "numpy")),
                   "Actual private installer and no framework/GPU context")
    plan = {**earned, "schema": "held_generic_fused_pack_attention_Adam1_v1",
        "prepared_utc": datetime.now(timezone.utc).isoformat(), "default_off": True, "dispatch_allowed": False,
        "job_label": "sft31_current_attention_generic_fused_pack_Adam1_resume_20261010_v1",
        "decision": "Verify variable-length generic fused packing in genuine original warm/reset/batch0/Adam1, exact six-rank counts, finite learner and restoration before matched gain or sustained promotion.",
        "scope": "Existing centered tensor-core math/native reductions/order; reusable packing, fused dS pointwise packing and scoped fill suppression only. Original synchronous raw P2P retained as isolated attention ablation.",
        "hold_reason": "Fresh source review/root admission/exclusive six-GPU allocation required.",
        "source_sha256": source_map,
        "fused_attention": {"root_admitted": False, "source_review_passed": False,
            "variable_T": [1225, 1952], "local_D": 256, "global_D": 512,
            "native_softmax_delta_and_order_preserved": True, "original_tensor_core_products_preserved": True,
            "scoped_fill_suppression": True, "performance_or_learner_quality_qualified": False},
        "fused_attention_prerequisites": prerequisites,
        "root_binding": {"AP_path": str(worker.AP), "MF_path": str(HERE / (PREFIX + "queue-manifest-v1.json")),
            "source_closure": "AP=prepare.source_sha256+PREP+rootreview; MF=AP.source_sha256+AP"},
        "held_commands": {"controller": [str(worker.ROOT / "benchmarks/.venv/bin/python"),
            str(HERE / (PREFIX + "controller-v1.py")), "--run", "--plan", str(worker.AP), "--output", "{output}"]},
        "source_preparation_verification": {"framework_imports": 0, "GPU_calls": 0,
            "worker_outer_source_sha256": hashlib.sha256(outer.encode()).hexdigest(),
            "worker_main_source_sha256": hashlib.sha256(main_route.encode()).hexdigest(),
            "controller_source_sha256": hashlib.sha256(controller_body.encode()).hexdigest(),
            "new_installer_path": str(worker.base.raw.STRICT_HELPER),
            "new_run_entry": str(worker.run.__globals__["ENTRY"]), "inherited_resource_limits_preserved": True}}
    plan.pop("root_source_admission")
    future = dict(earned["future_queue_schema"])
    future.update(command=plan["held_commands"]["controller"], label=plan["job_label"], decision=plan["decision"])
    plan["future_queue_schema"] = future
    worker.write(worker.PREP, plan)
    print(json.dumps({"held_packet": pin(worker.PREP), "source_files": len(source_map),
        "source_logical_bytes": sum(Path(p).stat().st_size for p in source_map), "GPU_calls": 0, "framework_imports": 0}))


if __name__ == "__main__": main()
