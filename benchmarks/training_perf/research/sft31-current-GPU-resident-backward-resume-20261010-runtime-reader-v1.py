"""Default-off scalar/source closure for the two completed-gradient return screens."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import signal
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = "sft31-current-GPU-resident-backward-resume-20261010-"
QUALIFICATION = dict(numerical=False, pilot=False, performance=False, broader_quality=False,
                     sustained=False, hardware_limit=False)
READ_LIMIT = 128 * 2**20


def require(condition, message):
    if not condition:
        raise ValueError(message)


class Budget:
    def __init__(self):
        self.bytes = 0

    def read(self, path):
        path = Path(path)
        size = path.stat().st_size
        require(0 < size <= 4 * 2**20 and self.bytes + size <= READ_LIMIT,
                "Bounded source/metadata reads")
        body = path.read_bytes()
        self.bytes += len(body)
        require(len(body) == size, "Stable source/metadata size")
        return body

    def record(self, path):
        path = Path(path)
        body = self.read(path)
        return {"path": str(path), "bytes": len(body), "sha256": hashlib.sha256(body).hexdigest()}

    def pinned(self, ref):
        require(set(ref) == {"path", "bytes", "sha256"}, "Exact actual evidence reference")
        body = self.read(ref["path"])
        require(len(body) == ref["bytes"] and hashlib.sha256(body).hexdigest() == ref["sha256"],
                "Actual source/evidence pin")
        return json.loads(body)


def closure(bound, budget):
    require(bound["root_cost_admitted"] is True and bound["reader_source"] ==
            budget.record(Path(__file__).resolve()), "Exact root-admitted reader")
    card = bound["GPU"]
    require(card in (3, 0), "Original retained operation card only")
    architecture = "SM89" if card == 3 else "SM120"
    suffix = "v1" if card == 3 else "sm120-v1"
    prep_path = HERE / (PREFIX + "preparation-" + suffix + ".json")
    ap_path = HERE / (PREFIX + "admitted-plan-" + suffix + ".json")
    prep = json.loads(budget.read(prep_path))
    plan, manifest = budget.pinned(bound["AP"]), budget.pinned(bound["MF"])
    require(Path(bound["AP"]["path"]) == ap_path and set(plan) == set(prep) | {"root_source_admission"}
            and prep["default_off"] and not prep["dispatch_allowed"]
            and not plan["default_off"] and plan["dispatch_allowed"]
            and all(plan[key] == value for key, value in prep.items()
                    if key not in ("default_off", "dispatch_allowed")), "Protected admitted operation")
    review_ref = plan["root_source_admission"]
    review = budget.pinned({key: review_ref[key] for key in ("path", "sha256")} |
                          {"bytes": Path(review_ref["path"]).stat().st_size})
    require(review["source_review_passed"] is True, "Actual root source review")
    job = ROOT / "benchmarks/results/training_perf/gpu_queue/jobs" / plan["job_label"]
    output = job / "worker"
    receipt_ref, launch_ref, scalar_ref = [budget.record(path) for path in
        (job / "receipt.json", job / "launch.json", output / "GPU-resident-return-screen.json")]
    receipt, launch, scalar = [budget.pinned(ref) for ref in (receipt_ref, launch_ref, scalar_ref)]
    expected_sources = {**prep["source_sha256"], str(prep_path): budget.record(prep_path)["sha256"],
                        str(ap_path): bound["AP"]["sha256"]}
    expected_command = [str(output) if value == "{output}" else value for value in prep["root_command"]]
    require(manifest["source_sha256"] == expected_sources
            and launch["source_sha256"] == expected_sources
            and launch["job_sha256"] == bound["MF"]["sha256"]
            and receipt["label"] == manifest["label"] == prep["job_label"]
            and receipt["command"] == launch["command"] == expected_command
            and [str(output) if value == "{output}" else value for value in manifest["command"]] == expected_command,
            "Actual MF/AP/source/argv lineage")
    require(receipt["exit_code"] == 0 and receipt["reason"] == "completed" and not receipt["timed_out"]
            and receipt["gpus"] == launch["gpus"] == manifest["gpus"] == [card]
            and manifest["kind"] == "diagnostic" and manifest["diagnostic_timing"] is True
            and manifest["cpu_threads"] == manifest["worker_threads"] == 1
            and manifest["timeout_seconds"] == 120 and manifest["max_ram_gib"] == 4
            and manifest["max_gpu_memory_mib"] == {str(card): 4096}
            and manifest["max_artifact_bytes"] == 64 * 2**20
            and launch["uuids"] == [prep["GPU"]["UUID"]] and len(launch["cores"]) == 1
            and launch["environment"]["CUDA_VISIBLE_DEVICES"] == prep["GPU"]["UUID"]
            and all(launch["environment"][key] == "1" for key in
                    ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")),
            "Actual closed card/CPU/resource allocation")
    # Historical trace source pins are not opened by this reader. Root binds their fresh
    # current+archive SHA proof separately; this is never inferred from their filenames.
    historic = budget.pinned(bound["historical_trace_source_closure"]) if bound.get(
        "historical_trace_source_closure") else None
    source_rows = []
    for path, digest in expected_sources.items():
        archive = job / "sources" / digest
        if path.endswith("-trace.json"):
            require(historic is not None and historic["job"] == str(job)
                    and historic["current_source_sha256"].get(path) == digest
                    and historic["archive_sha256"].get(str(archive)) == digest
                    and historic["root_verified"] is True, "Exact root historical trace source/archive proof required")
            row = {"path": path, "sha256": digest, "archive": str(archive), "verification": "pinned_root_proof"}
        else:
            current, retained = budget.record(path), budget.record(archive)
            require(current["sha256"] == retained["sha256"] == digest, "Current/archived source closure")
            row = {**current, "archive": str(archive), "verification": "fresh_reader_SHA"}
        source_rows.append(row)
    require(scalar["status"] == "ACTUAL_" + architecture +
            "_R32_GPU_RESIDENT_RETURN_SCREEN_COMPLETE_ALL_QUALIFICATION_HELD"
            and scalar["full_operations_completed"] == 8
            and scalar["references_computed"] == scalar["FP64_contractions"] == 0
            and scalar["flags_restored"] and scalar["owned_allocator_cleanup_pass"]
            and scalar["final_allocator_bytes"] == 0 and 0 < scalar["peak_allocator_bytes"] <= 3 * 2**30
            and scalar["whole_worker_seconds"] <= 90 and not scalar["secondary_cleanup_errors"]
            and not scalar.get("primary_error") and not any(scalar["qualification"].values())
            and len(set(scalar["lease_FDs"])) == 2
            and all(isinstance(fd, int) and fd >= 0 for fd in scalar["lease_FDs"]),
            "Actual inherited lease guards/complete operation/flags/allocator cleanup")
    require([case["kind"] for case in scalar["cases"]] == ["local", "global"], "Both original retained cases")
    exact, cases = True, []
    for case in scalar["cases"]:
        require([variant["completed_gradient_staging_device"] for variant in case["variants"]] ==
                ["cpu", "gpu"], "Matched current-G return-stage variants")
        for variant in case["variants"]:
            stage, scope = variant["completed_gradient_staging_device"], variant["strict_scope"]
            selected = prep["control_candidate_source"] if stage == "cpu" else prep["candidate_source"]
            inverse = scope["source_inverse"]
            require(variant["accumulator_device"] == "gpu" and variant["head_chunk"] == 32
                    and variant["original_forward_code_unchanged"] and scope["completed"]
                    and scope["rank"] == card and scope["class_backward_restored"]
                    and scope["flags_final"] == [False] * 5 and scope["CUBLAS_WORKSPACE_CONFIG"] is None
                    and scope["CUBLAS_environment_unchanged"] and not scope["secondary_errors"]
                    and scope["strict_region_counts"] == {"warmup": 2, "productive": 2}
                    and scope["complete_backward_calls"] == scope["False5_complete_backward_returns"] == 2
                    and scope["regions_restored_before_accumulation"] == 4
                    and inverse["candidate_source_path"] == selected["path"]
                    and inverse["accumulator_device"] == "gpu"
                    and inverse["complete_accumulators_staged_to_CPU_before_original_final_casts"] == (stage == "cpu"),
                    "Actual source-bound return/cast/lifetime/restoration contract")
            require(set(variant["metrics"]) == {"Y", "gQ", "gK", "gV"}, "Complete four-output scope")
            for metric in variant["metrics"].values():
                require(metric["repeat"]["finite"] and metric["repeat"]["passed"]
                        and metric["CPU_staged_return_pair_diagnostic"]["finite"]
                        and metric["CPU_staged_return_pair_diagnostic"]["passed"], "Unchanged paired/repeat floating policy")
                exact &= metric["exact_repeat"] and metric["exact_CPU_staged_return"]
        cases.append(case)
    artifact_bytes = sum(path.stat().st_size for path in output.rglob("*") if path.is_file())
    require(artifact_bytes <= 64 * 2**20 and scalar_ref["bytes"] <= 2**20, "Actual operation artifact limits")
    return {"schema": "root_R32_GPU_resident_return_actual_closure_v1", "closed_UTC":
            datetime.datetime.now(datetime.timezone.utc).isoformat(), "status": "CLOSED_" + architecture +
            "_GPU_RESIDENT_RETURN_OPERATION_DIAGNOSTIC_ALL_QUALIFICATION_HELD",
            "runtime_source_archive_queue_lease_cleanup_closure_passed": True,
            "actual_CPU_GPU_pair_and_repeat_diagnostics_passed": True,
            "all16_exact_repeat_and_CPU_staged_return_diagnostics": bool(exact),
            "source_registry": source_rows, "AP": bound["AP"], "MF": bound["MF"],
            "actual_receipt": receipt_ref, "actual_launch": launch_ref, "actual_scalar_report": scalar_ref,
            "full_operations": 8, "learner_updates": 0, "GPU": card, "architecture": architecture,
            "queue_wall_seconds": receipt["wall_seconds"], "worker_seconds": scalar["whole_worker_seconds"],
            "peak_allocator_bytes": scalar["peak_allocator_bytes"], "final_allocator_bytes": 0,
            "artifact_bytes": artifact_bytes, "cases": cases, "qualification": QUALIFICATION,
            "limits": ["Lease validity follows actual executed FD guard and launch; no post-closure availability inference.",
                       "Native class and private namespace restoration follow source-bound scope receipts; no production registry installed.",
                       "Existing absolute/reference failures remain held; no training quality, controlled speed or hardware bound.",
                       "Ordered operation timing/energy includes profiler and clock/cache confounds."],
            "tensor_payload_bytes_read": 0, "raw_trace_payload_bytes_read": 0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--bound", type=Path)
    parser.add_argument("--result", type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"tensor_trace_framework_GPU_reads":0}')
        return
    require(args.bound and args.result, "Root-bound closed reader command")
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("Closed scalar reader30s")))
    signal.alarm(30)
    budget, started = Budget(), time.monotonic()
    try:
        result = closure(json.loads(budget.read(args.bound)), budget)
    finally:
        signal.alarm(0)
    result.update(CPU_read_bytes=budget.bytes, CPU_seconds=time.monotonic() - started)
    body = json.dumps(result, indent=2) + "\n"
    require(len(body.encode()) <= 2**20 and not args.result.exists(), "New bounded scalar closure only")
    args.result.write_text(body)
    print(json.dumps({"status": result["status"], "CPU_read_bytes": budget.bytes,
                      "CPU_seconds": result["CPU_seconds"], "qualification": QUALIFICATION}))


if __name__ == "__main__":
    main()
