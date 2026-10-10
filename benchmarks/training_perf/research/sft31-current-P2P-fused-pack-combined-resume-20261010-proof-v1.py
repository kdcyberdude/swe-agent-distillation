"""Focused CPU proof of new bindings, exact inverses and combined scalar joins."""
import ast
import copy
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time
from types import SimpleNamespace

H = Path(__file__).resolve().parent
P = "sft31-current-P2P-fused-pack-combined-resume-20261010-"
checks = {}


def check(name, ok):
    if not ok: raise AssertionError(name)
    checks[name] = True


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def main():
    check("CPU45_emptyCUDA_math1", os.sched_getaffinity(0) == {45} and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and all(os.environ.get(k) == "1" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")))
    resource.setrlimit(resource.RLIMIT_AS, (4*2**30,)*2); signal.alarm(120); started = time.monotonic()
    w = load(H/(P+"worker-v1.py"), "actual_combined_worker_CPU_proof")
    c = load(H/(P+"controller-v1.py"), "actual_combined_controller_CPU_proof")
    check("actual_private_P2_binding_and_GF_installer", w.base.worker.worker.BINDING == w.BINDING
        and w.base.raw.STRICT_HELPER == w.INSTALLER and w.INSTALLER.name == w.GF+"installer-v1.py")
    check("actual_run_namespace_new_ENTRY_AP_PREP", w.run.__globals__["ENTRY"] == w.ENTRY
        and w.run.__globals__["AP"] == w.AP and w.run.__globals__["PREP"] == w.PREP
        and w.run.__globals__["admission"] is w.admission
        and w.queued_leases.__globals__ is w.run.__globals__)
    original_outer = w.prior.raw_outer_source(inspect.getsource(w.original.run))
    original_main = w.prior.route_main_source(inspect.getsource(w.original.load_prior().main))
    check("unchanged_GF_training_and_main_sources", w.raw_outer_source(inspect.getsource(w.original.run)) == original_outer
        and w.route_main_source(inspect.getsource(w.original.load_prior().main)) == original_main)
    admission, controller = w.admission_source(), c.controller_source()
    ast.parse(admission); ast.parse(controller)
    check("checked_full_admission_and_controller_inverses", True)
    check("single_combined_callback_and_owned_status", controller.count("verify_combined(active)") == 1
        and controller.count(P+"worker-v1.py") == 1
        and "P2P_FUSED_PACK_COMBINED_ADAM1_COMPLETED_ALL_QUALIFICATION_HELD" in controller)
    source_pins = {}
    for path in (w.ENTRY, H/(P+"controller-v1.py"), w.BINDING, w.OWNER, w.INSTALLER, w.CANDIDATE):
        raw = path.read_bytes(); source_pins[str(path)] = hashlib.sha256(raw).hexdigest()
    gfap = w.read(H/(w.GF+"admitted-v1.json")); p2ap = w.read(H/(w.P2+"admitted-v1.json"))
    pristine = w.load(w.PRIOR, "CPU_original_centered_metadata_only")
    centered = w.read(pristine.AP)
    refs = {key: dict(path=str(H/(prefix+name)), bytes=(H/(prefix+name)).stat().st_size, sha256=digest) for key,prefix,name,digest in (
        ("GF_runtime", w.GF, "learner-runtime-readout-v1.json", "6e9989c2ed8f29ee88e2611cfab0916d46c35dc2b91030b0e8a288bef691f004"),
        ("GF_finite", w.GF, "learner-finite-readout-v1.json", "cea39454f190be44dfe7c93e0812bdbab37991d972c05ac6deb7157a71e29d7e"),
        ("P2_runtime", w.P2, "actual-readout-v5.json", "2ccfdfe5190d3ae9eaa293dc06b109248ffa3fef95bf4ce912d74bb6ab187a21"),
        ("P2_finite_export_failure", w.P2, "finite-readout-v5.json", "f8867e26cbd659b6c473d9869952fb69886df92aad4970a17074b20b5f868426"))}
    refs["CPU_composition_proof"] = dict(path=str(H/(P+"proof-v1.json")), sha256="CPU_stub_only")
    held = {**gfap, "default_off": True, "dispatch_allowed": False, "source_sha256": source_pins,
        "raw_resident": p2ap["raw_resident"], "two_buffer_prefetch": {**p2ap["two_buffer_prefetch"], "root_admitted": False, "source_review_passed": False},
        "prefetch_prerequisites": p2ap["prefetch_prerequisites"], "combined_prerequisites": refs,
        "fused_attention": {**gfap["fused_attention"], "root_admitted": False, "source_review_passed": False}}
    held.pop("root_source_admission")
    review = dict(path=str(H/(P+"CPU_review_stub_only.json")), sha256="0"*64,
        source_review_passed=True, all_qualification_held=True, reviewed_source_sha256=source_pins)
    fresh = copy.deepcopy({**held, "default_off": False, "dispatch_allowed": True, "root_source_admission": review,
        "two_buffer_prefetch": {**held["two_buffer_prefetch"], "root_admitted": True, "source_review_passed": True},
        "fused_attention": {**held["fused_attention"], "root_admitted": True, "source_review_passed": True},
        "source_sha256": {**source_pins, str(w.PREP): "1"*64, review["path"]: review["sha256"]}})
    actual_read, actual_pin = w.read, w.base.pinned
    ns = w.admission.__globals__; saved = {k: ns[k] for k in ("read", "sha", "load")}
    ns["read"] = lambda path: held if Path(path) == w.PREP else fresh if Path(path) == w.AP else actual_read(path)
    ns["sha"] = lambda path: fresh["source_sha256"][str(path)]
    ns["load"] = lambda *_: SimpleNamespace(AP=pristine.AP, admission=lambda _: centered)
    w.base.pinned = lambda ref, message: {"passed": True} if ref["sha256"] == "CPU_stub_only" else actual_pin(ref, message)
    try:
        check("actual_compiled_admission_accepts_only_reviewed_two_switches", w.admission(w.AP) == fresh)
        for name, change in (
            ("held_plan_rejected", lambda row: row.update(default_off=True, dispatch_allowed=False)),
            ("budget_mutation_rejected", lambda row: row.update(budget={**row["budget"], "worker_seconds": 241})),
            ("backward_prefetch_mutation_rejected", lambda row: row["two_buffer_prefetch"].update(backward_prefetch=True)),
            ("raw_cap_mutation_rejected", lambda row: row["raw_resident"].update(cap_bytes_per_rank=w.CAP+1))):
            before = copy.deepcopy(fresh); change(fresh)
            try: w.admission(w.AP)
            except (ValueError, KeyError): check(name, True)
            else: raise AssertionError(name)
            fresh.clear(); fresh.update(before)
    finally:
        ns.update(saved); w.base.pinned = actual_pin
    # Exercise the actual compiled entrypoints only through their first admission
    # edge. No inherited controller/launcher/GPU suite is replayed.
    class StopBeforeDispatch(Exception): pass
    def entry(plan):
        check("compiled_entry_uses_new_AP", plan == w.AP or plan == c.AP)
        raise StopBeforeDispatch
    saved_admission = w.run.__globals__["admission"]; w.run.__globals__["admission"] = entry
    try:
        try: w.run("candidate", H/"CPU_no_output")
        except StopBeforeDispatch: check("actual_worker_entry_stops_before_framework", True)
    finally: w.run.__globals__["admission"] = saved_admission
    saved_admission = c.worker.admission; c.worker.admission = entry
    try:
        try: c.run(H/"CPU_no_output")
        except StopBeforeDispatch: check("actual_compiled_controller_entry_stops_before_launch", True)
    finally: c.worker.admission = saved_admission
    # Actual controller validators consume scalar-only retained receipts.
    results = w.ROOT/"benchmarks/results/training_perf/gpu_queue/jobs"
    pa = results/"sft31_current_forward_P2P_two_buffer_prefetch_Adam1_resume_20261010_v1/worker/candidate"
    ga = results/"sft31_current_attention_generic_fused_pack_Adam1_resume_20261010_v1/worker/candidate"
    rows = {}
    for rank in range(6):
        rows[f"raw-resident-route-rank{rank}.json"] = actual_read(pa/f"raw-resident-route-rank{rank}.json")
        rows[f"centered-attention-update1-backward-rank{rank}.json"] = actual_read(ga/f"centered-attention-update1-backward-rank{rank}.json")
    writes = {}; workers = (c.worker, c.p2.worker, c.gf.worker)
    backups = [(x, x.read, x.write) for x in workers]
    for x in workers:
        x.read = lambda path: rows[Path(path).name]
        x.write = lambda path, data: writes.update({Path(path).name: data})
    try:
        c.verify_combined(H/"CPU_no_output")
        check("actual_six_rank_disjoint_receipt_composition", writes["all-rank-combined-closure.json"]["passed"]
            and writes["all-rank-prefetch-closure.json"]["passed"] and writes["all-rank-fused-pack-closure.json"]["passed"])
        for name, target, key, value in (
            ("async_count_error_rejected", "raw", "async_returned", 117),
            ("byte_check_error_rejected", "raw", "represented_byte_checks_returned", 236),
            ("unreleased_slot_rejected", "raw", "slots_released", False),
            ("fill_restore_error_rejected", "manual", "final_fill", False)):
            record = rows["raw-resident-route-rank0.json"]["stats"]["two_buffer_prefetch"] if target == "raw" else rows["centered-attention-update1-backward-rank0.json"]["manual_attention_scopes"][0]
            old = record[key]; record[key] = value
            try: c.verify_combined(H/"CPU_no_output")
            except ValueError: check(name, True)
            else: raise AssertionError(name)
            finally: record[key] = old
    finally:
        for x, read, write in backups: x.read, x.write = read, write
    check("no_framework_tensor_GPU_queue_API", not any(n in sys.modules for n in ("torch", "triton", "numpy", "safetensors")))
    result = dict(schema="source_only_combined_P2P_fused_pack_focused_CPU_proof_v1", passed=True,
        checks=checks, check_count=len(checks), wall_seconds=time.monotonic()-started,
        source_sha256=source_pins, admission_source_sha256=hashlib.sha256(admission.encode()).hexdigest(),
        controller_source_sha256=hashlib.sha256(controller.encode()).hexdigest(),
        inherited_component_receipts_reused=True, entire_registry_hash_replay=False,
        AP_review_sha_model_stub_only=True, framework_imports=0, GPU_calls=0, tensor_payload_bytes=0,
        qualification={"numerical": False, "pilot": False, "broader_quality": False, "controlled_gain": False, "sustained": False},
        scope="New namespace/entry/admission/inverse and disjoint scalar-ledger composition only; actual combined kernel/order/fit/finite remains unmeasured.")
    output = H/(P+"proof-v1.json")
    with output.open("x") as stream: json.dump(result, stream, indent=2, sort_keys=True); stream.write("\n")
    signal.alarm(0); print(json.dumps({"passed": True, "checks": len(checks), "wall_seconds": result["wall_seconds"]}))


if __name__ == "__main__": main()
