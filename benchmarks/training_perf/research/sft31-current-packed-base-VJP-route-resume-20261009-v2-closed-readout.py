"""Default-off scalar/provenance readout of the closed transient native VJP job."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import threading
import time


ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-packed-base-VJP-route-resume-20261009"
LABEL = "sft31_current_transient_BF16_native_VJP_resume_20261009_gpu2_v2"
JOB = ROOT / "benchmarks/results/training_perf/gpu_queue/jobs" / LABEL
GPU_AP = HERE / (PREFIX + "-admitted-plan-v2.json")
MF = HERE / (PREFIX + "-manifest-admitted-v2.json")
MAX_FILE = 4 * 2**20
MAX_JOB = 128 * 2**20


def require(condition, message):
    if not condition:
        raise ValueError(message)


def scalar_policy(entry, key, finite):
    value = entry[key]
    expected = finite and not value["element_outliers"] and not value["row_outliers"]
    require(value["passes_predeclared_sampled_component_budget"] is expected,
            "Scalar policy declaration/outlier/finite mismatch")
    return {"passes": expected, "elements": value["sampled_elements"],
            "coordinate_outliers": len(value["element_outliers"]),
            "row_outliers": len(value["row_outliers"])}


def classify(worker, receipt, represented, complete_regression):
    error = worker.get("error", "")
    if receipt["timed_out"] or "resource_violation" in receipt:
        return "UNQUALIFIED_QUEUE_RESOURCE_OR_TIMEOUT_FAILURE"
    if (receipt["exit_code"] == 1 and represented and complete_regression
            and worker.get("no_surviving_dense_GPU_W") is True
            and error == "ValueError('Owned dense W/cache allocator cleanup failed')"):
        return "UNQUALIFIED_ALLOCATOR_CLEANUP_FAILURE_WITH_REPRESENTATION_REGRESSION_PASS"
    if "Original represented-input regression gate failed" in error:
        return "UNQUALIFIED_NATIVE_REPLAY_OR_CANDIDATE_REGRESSION_FAILURE"
    if "Original BF16 represented weight changed" in error or "Complete BF16 representation mismatch" in error:
        return "UNQUALIFIED_REPRESENTATION_FAILURE"
    if receipt["exit_code"] == 0:
        require(represented and complete_regression
                and worker.get("no_surviving_dense_GPU_W") is True
                and worker["status"] == "REPRESENTATION_AND_TRANSIENT_NATIVE_REGRESSION_SCREEN_PASSED_ABSOLUTE_ACCURACY_HELD",
                "C0 missing its original semantic/lifecycle declarations")
        return "SCOPED_REPRESENTATION_NATIVE_REGRESSION_PASS_ABSOLUTE_ACCURACY_HELD"
    return "UNQUALIFIED_RUNTIME_FAILURE_SEMANTIC_COMPLETION_UNKNOWN"


def allocator_scalars(worker):
    names = ("initial_allocator_allocated_bytes", "allocator_after_owned_tensor_release_bytes",
             "allocator_after_framework_workspace_clear_bytes", "framework_workspace_clear_released_bytes",
             "final_allocator_allocated_bytes")
    values = {name: worker.get(name) for name in names}
    for name, value in values.items():
        require(value is None or type(value) is int, "Allocator declaration must be an integer")
        require(value is None or name == "framework_workspace_clear_released_bytes" or value >= 0,
                "Allocator allocation declaration cannot be negative")
    complete = all(value is not None for value in values.values())
    gate = None
    if complete:
        require(values["final_allocator_allocated_bytes"] == values["allocator_after_framework_workspace_clear_bytes"],
                "Final/after-clear allocation scalar mismatch")
        require(values["framework_workspace_clear_released_bytes"] ==
                values["allocator_after_owned_tensor_release_bytes"] - values["allocator_after_framework_workspace_clear_bytes"],
                "Named workspace release delta scalar mismatch")
        gate = values["final_allocator_allocated_bytes"] <= values["initial_allocator_allocated_bytes"]
    return {"complete": complete, "original_final_le_initial_gate_pass": gate, "values": values,
            "before_workspace_scope": "allocator_after_owned_tensor_release_bytes is the recorded immediate pre-clear value"}


def main():
    began = time.monotonic()
    stopped = threading.Event()
    def expire():
        if not stopped.wait(120):
            os._exit(124)
    threading.Thread(target=expire, daemon=True).start()
    def alarm(_signal, _frame):
        raise TimeoutError("CPU readout120-second limit exceeded")
    signal.signal(signal.SIGALRM, alarm)
    signal.alarm(120)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root-admitted-plan", required=True)
    args = parser.parse_args()
    evidence = {}
    def text(path, digest=None):
        path = Path(path)
        require(path.is_absolute() and path.is_file() and not path.is_symlink(), "Owned regular evidence file required")
        require(path.stat().st_size <= MAX_FILE, "Text evidence exceeds4MiB")
        data = path.read_bytes()
        actual = hashlib.sha256(data).hexdigest()
        require(digest is None or actual == digest, "Evidence SHA mismatch: " + str(path))
        evidence[str(path)] = {"sha256": actual, "bytes": len(data)}
        return data.decode()
    def read(path, digest=None):
        return json.loads(text(path, digest))
    cpu_path = Path(args.root_admitted_plan)
    cpu = read(cpu_path)
    require(cpu.get("root_admitted") is True, "Root CPU admission required")
    require(cpu["reader"] == str(Path(__file__).resolve()), "Exact reader required")
    text(Path(__file__).resolve(), cpu["reader_sha256"])
    require(cpu["job"] == str(JOB) and cpu["CPU_affinity"] == [46]
            and list(os.sched_getaffinity(0)) == [46] and cpu["math_threads"] == 1
            and cpu["seconds"] == 120 and cpu["AS_limit_bytes"] == 512 * 2**20,
            "Exact bounded source/metadata CPU admission required")
    soft_as = resource.getrlimit(resource.RLIMIT_AS)[0]
    require(0 < soft_as <= cpu["AS_limit_bytes"], "Actual512MiB address-space cap required")
    require(all(os.environ.get(k) == "1" for k in
                ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")), "Math thread caps required")
    closed_pins = {str(GPU_AP), str(MF), *(str(JOB / name) for name in ("job.json", "launch.json", "receipt.json"))}
    if (JOB / "worker/operation.json").exists():
        closed_pins.add(str(JOB / "worker/operation.json"))
    require(set(cpu["source_sha256"]) >= closed_pins, "GPU AP/MF and closed scalar receipts must be CPU pinned")
    for path, digest in cpu["source_sha256"].items():
        require(Path(path).suffix in (".py", ".pyi", ".json", ".md"), "CPU pins may only contain text metadata/source")
        text(path, digest)
    gpu_ap = read(GPU_AP, cpu["source_sha256"][str(GPU_AP)])
    mf = read(MF, cpu["source_sha256"][str(MF)])
    design = read(gpu_ap["design_path"], gpu_ap["design_sha256"])
    plan = design["operation_packet"]
    root_review = read(gpu_ap["root_source_review"]["path"], gpu_ap["root_source_review"]["sha256"])
    launcher = text(gpu_ap["bounded_launcher"]["path"], gpu_ap["bounded_launcher"]["sha256"])
    require(gpu_ap["root_admitted"] is True and gpu_ap["decision"] == plan["decision"], "GPU admission/design mismatch")
    require(gpu_ap["bounded_launcher"]["sha256"] == "a73eac07176fee43f5de21c4e85de738587743ce5ccbf54623df25059a18808c"
            and "resource.RLIMIT_FSIZE, (4 * 2**20, 4 * 2**20)" in launcher, "Pinned4MiB bounded launcher required")
    require(root_review["output_cap"]["job_total_limit_bytes"] == MAX_JOB
            and root_review["output_cap"]["RLIMIT_FSIZE_bytes"] == MAX_FILE, "Root storage contract mismatch")
    job = read(JOB / "job.json")
    launch = read(JOB / "launch.json")
    receipt = read(JOB / "receipt.json")
    require(job == mf and launch["job_sha256"] == evidence[str(JOB / "job.json")]["sha256"], "Actual job/MF/launch mismatch")
    require(job["label"] == receipt["label"] == LABEL and job["gpus"] == launch["gpus"] == receipt["gpus"] == [2], "Exact physicalGPU2 job required")
    require((job["cpu_threads"], job["worker_threads"], job["max_ram_gib"], job["timeout_seconds"], job["max_gpu_memory_mib"])
            == (1, 1, 8, 120, {"2": 4096}), "Original queue resource bounds changed")
    require(plan["worker_seconds"] == 90 and plan["queue_timeout_seconds"] == 120
            and plan["board_used_cap_bytes"] == 4 * 2**30 and plan["allocator_cap_bytes"] == 5 * 2**29
            and plan["host_RAM_cap_bytes"] == 8 * 2**30, "Original worker resource bounds changed")
    require(launch["uuids"] == [plan["GPU_UUID"]] and launch["environment"]["CUDA_VISIBLE_DEVICES"] == plan["GPU_UUID"]
            and len(launch["cores"]) == 1, "Actual allocation/environment mismatch")
    actual_command = [x.replace("{output}", str(JOB / "worker")) for x in mf["command"]]
    require(launch["command"] == receipt["command"] == actual_command, "Actual launcher/args mismatch")
    require(launch["source_sha256"] == job["source_sha256"] and all(job["source_sha256"][k] == v for k, v in plan["source_sha256"].items()), "Actual source closure mismatch")
    elapsed = (datetime.fromisoformat(receipt["finished_utc"]) - datetime.fromisoformat(launch["started_utc"])).total_seconds()
    require(elapsed >= 0 and abs(elapsed - receipt["wall_seconds"]) < .1 and type(receipt["exit_code"]) is int, "Closed actual clock/exit receipt required")
    files = [x for x in JOB.rglob("*") if x.is_file()]
    require(not any(x.is_symlink() for x in files), "Archive symlinks are not source snapshots")
    total = sum(x.stat().st_size for x in files)
    require(total <= MAX_JOB, "Actual128MiB job storage bound exceeded")
    archives = {x.name: x for x in (JOB / "sources").iterdir()}
    require(set(archives) == set(job["source_sha256"].values()), "Exact content-named archive closure required")
    archive_summary = []
    for original, digest in job["source_sha256"].items():
        original = Path(original)
        archived = archives[digest]
        require(archived.is_file() and archived.stat().st_size == original.stat().st_size, "Source/archive stat mismatch")
        payload = original.suffix == ".safetensors"
        if not payload:
            require(original.suffix in (".py", ".pyi", ".json", ".md"), "Undeclared source format")
            text(original, digest)
            text(archived, digest)
        archive_summary.append({"original": str(original), "archive": str(archived), "declared_sha256": digest,
                                "bytes": archived.stat().st_size, "SHA_recomputed_here": not payload,
                                "payload_integrity_scope": "Queue/admitted-worker hash attestation; stat join only, no payload read" if payload else "Direct text hash"})
    process_names = {"worker/operation.json", "worker/resource-limit.json", "log.txt"}
    process_files = [x for x in files if str(x.relative_to(JOB)) in process_names]
    require(all(x.stat().st_size <= MAX_FILE for x in process_files), "Actual process file exceeds4MiB")
    metadata_files = [x for x in files if x.parent != JOB / "sources" and str(x.relative_to(JOB)) not in process_names]
    require({str(x.relative_to(JOB)) for x in metadata_files} == {"job.json", "launch.json", "receipt.json"}
            and sum(x.stat().st_size for x in metadata_files) <= 2 * 2**20, "Undeclared job metadata/storage")
    operation_path = JOB / "worker/operation.json"
    worker = read(operation_path) if operation_path.exists() else {"status": "NO_SCALAR_REPORT"}
    if (JOB / "log.txt").exists():
        text(JOB / "log.txt")
    if (JOB / "worker/resource-limit.json").exists():
        read(JOB / "worker/resource-limit.json")
    runtime = worker.get("runtime")
    if "actual_Torch_UUID" in worker:
        require(worker["actual_Torch_UUID"] == plan["GPU_UUID"], "Direct actual Torch UUID mismatch")
    if runtime:
        require(worker.get("actual_Torch_UUID") == plan["GPU_UUID"]
                and type(worker.get("initial_allocator_allocated_bytes")) is int,
                "Direct v2 runtime UUID/initial allocator scalar missing")
        require([runtime[k] for k in ("torch", "torch_git", "cuda", "capability")] ==
                [plan[k] for k in ("torch_version", "torch_git", "cuda_version", "capability")]
                and runtime["BF16_reduced_precision_reduction"] is False, "Direct runtime scalar mismatch")
    if "admission_sha256" in worker:
        require(worker["admission_sha256"] == evidence[str(GPU_AP)]["sha256"]
                and worker["design_sha256"] == gpu_ap["design_sha256"]
                and worker["worker_sha256"] == plan["worker_sha256"], "Direct-worker provenance mismatch")
        fds = worker["observed_lease_FDs"]
        require(len(fds) == 2 and len(set(fds)) == 2 and all(type(x) is int and x >= 0 for x in fds), "Direct lease-FD declaration missing")
        require(worker["new_FP64_contractions"] == 0 and all(worker[k] is False for k in
                    ("numerical_qualified", "training_quality_qualified", "performance_qualified")), "Operation promoted beyond scope")
    cases = {}
    for name, entry in worker.get("cases", {}).items():
        require(name in plan["cases"] and entry["original_shape"] == plan["case_shapes"][name], "Original case geometry changed")
        diag = entry["exact_hashes_diagnostic_only"]
        paired = scalar_policy(entry, "paired_native_regression_policy", diag["native_vs_candidate"]["finite"])
        replay = scalar_policy(entry, "original_retained_gI_replay_policy", diag["native_vs_retained"]["finite"])
        require(paired["elements"] == replay["elements"] == plan["case_shapes"][name][0] * 5376, "Incomplete regression output")
        cases[name] = {"finite": entry["finite"], "paired": paired, "native_replay": replay,
                       "byte_exact_diagnostics_only": {k: v["byte_exact"] for k, v in diag.items()},
                       "phase_seconds_diagnostic_only": entry["phase_wall_seconds_diagnostic_includes_output_copy"]}
        if name == "full1024":
            higher = entry["reused_sampled_higher_reference"]
            require(higher["historical_absolute_gate_failure_remains_visible"] is True and higher["no_reference_recomputation"] is True, "Historical accuracy hold waived")
            cases[name]["higher_sampled_accuracy_declarations"] = {k: {"passes": higher[k]["passes_predeclared_sampled_component_budget"],
                "sampled_elements": higher[k]["sampled_elements"], "coordinate_outliers": higher[k]["element_outliers"],
                "row_outliers": higher[k]["row_outliers"]} for k in ("native", "candidate")}
        else:
            require(entry["tail_higher_precision_accuracy"] == "unknown: no retained tail13 higher reference", "Tail reference invented")
    represented = worker.get("represented_weight_complete_byte_exact") is True
    if represented:
        require(worker["represented_weight_sha256"] == plan["represented_weight_sha256"], "Represented W digest mismatch")
    complete_regression = set(cases) == set(plan["cases"]) and all(x["finite"] and x["paired"]["passes"] and x["native_replay"]["passes"] for x in cases.values())
    require(not cases or runtime is not None, "Case declarations without runtime proof")
    status = classify(worker, receipt, represented, complete_regression)
    allocator = allocator_scalars(worker)
    if receipt["exit_code"] == 0:
        require(allocator["complete"] and allocator["original_final_le_initial_gate_pass"],
                "C0 violates original exact allocator baseline guard")
    old = read(HERE / "sft31-w4-input-vjp-component-v2-independent-readout-v1.json", job["source_sha256"][str(HERE / "sft31-w4-input-vjp-component-v2-independent-readout-v1.json")])
    historical_coordinates = {(x["row"], x["column"]) for x in old["outliers_independently_CPU_fsum_checked"]}
    current_higher_join = None
    if "full1024" in cases:
        higher = worker["cases"]["full1024"]["reused_sampled_higher_reference"]
        current_higher_join = {}
        for name, finite in (("native", worker["cases"]["full1024"]["exact_hashes_diagnostic_only"]["native_vs_retained"]["finite"]),
                             ("candidate", worker["cases"]["full1024"]["finite"])):
            declaration = scalar_policy(higher, name, finite)
            require(declaration["elements"] == len(plan["higher_reference"]["rows"]) * len(plan["higher_reference"]["columns"]),
                    "Original higher-reference sample geometry changed")
            current_higher_join[name] = {"scalar_policy": declaration,
                "historical_outlier_coordinates_match": {(x["row"], x["column"]) for x in higher[name]["element_outliers"]} == historical_coordinates}
    peaks = worker.get("peaks")
    bounds = None if peaks is None else (peaks["board_used_bytes"] <= plan["board_used_cap_bytes"] and
            peaks["host_RSS_bytes"] <= plan["host_RAM_cap_bytes"] and peaks["allocator_allocated_bytes"] <= plan["allocator_cap_bytes"])
    output = {"schema": "sft31_transient_native_VJP_closed_scalar_provenance_readout_v2",
        "created_UTC": datetime.now(timezone.utc).isoformat(), "status": status,
        "scope": "Scalar declarations and exact source/receipt joins only; independent numerical recomputation unknown.",
        "job": str(JOB), "queue_receipt": receipt, "direct_worker_status": worker["status"], "direct_worker_error": worker.get("error"),
        "runtime": runtime, "actual_launch_UUIDs": launch["uuids"], "actual_Torch_UUID_direct_scalar": worker.get("actual_Torch_UUID"),
        "Torch_UUID_proof_scope": "Direct v2 actual Torch UUID scalar agrees with pinned Torch/NVML guard and exact launch allocation. Missing runtime evidence remains unknown on early failures.",
        "observed_inherited_lease_FDs": worker.get("observed_lease_FDs"), "lease_scope": "Launch-time inherited lock checks attested by pinned worker; no claim of current GPU ownership/availability.",
        "complete_W_representation_declared_pass": represented if represented else None,
        "all_original_cases_regression_declared_pass": complete_regression, "cases": cases,
        "cleanup": {"no_surviving_dense_GPU_W": worker.get("no_surviving_dense_GPU_W"),
            "final_allocator_allocated_bytes": worker.get("final_allocator_allocated_bytes"),
            "initial_allocator_baseline_direct_scalar": worker.get("initial_allocator_allocated_bytes"),
            "allocator_after_owned_tensor_release_bytes": worker.get("allocator_after_owned_tensor_release_bytes"),
            "allocator_before_named_workspace_clear_bytes": worker.get("allocator_after_owned_tensor_release_bytes"),
            "allocator_after_framework_workspace_clear_bytes": worker.get("allocator_after_framework_workspace_clear_bytes"),
            "framework_workspace_clear_released_bytes": worker.get("framework_workspace_clear_released_bytes"),
            "scalar_consistency": allocator,
            "original_allocator_gate_pass": allocator["original_final_le_initial_gate_pass"],
            "failure_scope": "Cleanup failure cannot be relabelled numerical; named clear before/after/delta describe only this operation. No allocator allowance or gate waiver."},
        "resource_observations": {"whole_worker_seconds": worker.get("wall_seconds"), "worker_limit_seconds": 90,
            "outer_wall_seconds": receipt["wall_seconds"], "outer_limit_seconds": 120, "peaks": peaks, "sampled_memory_bounds_pass": bounds,
            "scope": "Worker sampling/allocator fraction and external queue bounds; unsampled transients unknown.90s Python watchdog versus120s independent outer timeout remain distinct."},
        "storage": {"actual_total_job_bytes_including_archives": total, "total_job_limit_bytes": MAX_JOB,
            "actual_source_archive_bytes": sum(x.stat().st_size for x in archives.values()), "process_file_cap_bytes": MAX_FILE,
            "process_files": [{"path": str(x), "bytes": x.stat().st_size} for x in process_files], "archives": archive_summary},
        "historical_absolute_accuracy_hold": old["predeclared_accuracy_budget"], "current_higher_sample_join": current_higher_join,
        "tail13_higher_precision_accuracy": "unknown",
        "qualification": {"independent_numerical_recomputation": None, "numerical": False, "pilot_training_quality": False,
            "broader_quality": False, "performance": False, "useful_MFU_improvement": None, "whole_training_promotion": False, "physics_limit": False},
        "evidence": evidence, "CPU_resources": {"affinity": list(os.sched_getaffinity(0)), "math_threads": 1,
            "seconds": time.monotonic() - began, "peak_RSS_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            "framework_GPU_model_tensor_trace_payload_calls": 0}}
    target = Path(cpu["output"])
    require(target.is_absolute() and target.is_relative_to(HERE) and not target.exists(), "New owned research output required")
    encoded = json.dumps(output, indent=2, allow_nan=False) + "\n"
    require(len(encoded.encode()) <= MAX_FILE, "Readout output exceeds4MiB")
    with target.open("x") as handle:
        handle.write(encoded)
    signal.alarm(0)
    stopped.set()


if __name__ == "__main__":
    main()
