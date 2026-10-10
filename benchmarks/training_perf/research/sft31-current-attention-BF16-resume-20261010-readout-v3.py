"""CPU45 bounded source/metadata reader; no framework or payload access."""
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import sys
import time
from datetime import datetime, timezone

START = time.monotonic()
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = "sft31-current-attention-BF16-resume-20261010-"
MAX_BYTES = 16 * 2**20
reads, checks, read_bytes = {}, {}, 0

def check(name, value):
    if not value:
        raise AssertionError(name)
    checks[name] = True

def read(path, *, source_archive=False):
    global read_bytes
    path = Path(path).resolve()
    if path in reads:
        return reads[path][0]
    check("forbidden_payload_and_raw_trace_paths_absent",
          not path.name.endswith((".safetensors", ".pt", ".npz", ".tar", ".gz"))
          and "-trace.json" not in path.name)
    check("bounded_each_plaintext_source_metadata", path.stat().st_size <= MAX_BYTES)
    blob = path.read_bytes()
    read_bytes += len(blob)
    check("source_metadata_total_at_most16MiB", read_bytes <= MAX_BYTES)
    reads[path] = (blob, dict(path=str(path), bytes=len(blob),
                            sha256=hashlib.sha256(blob).hexdigest(), source_snapshot=source_archive))
    return blob

def pin(path):
    read(path)
    return {k:v for k,v in reads[Path(path).resolve()][1].items() if k != "source_snapshot"}

def data(path):
    return json.loads(read(path))

def simple_metrics(metric):
    return {k:v for k,v in metric.items() if k not in
            ("first32_coordinate_outliers", "scope")}

policy_path = HERE / (PREFIX + "numerical-policy-v1.json")
policy = data(policy_path)
check("unchanged_pre_output_policy", pin(policy_path)["sha256"] ==
      "26ef7c50739bccc2803388bf4c00c7491adf1a0605db7238e0fd77c99dea19db"
      and not policy["new_candidate_outputs_seen"])
root_admission_path = HERE / (PREFIX + "root-actual-admission-v3.json")
root_admission = data(root_admission_path)
check("actual_root_admission_passed", root_admission["passed"] and
      pin(root_admission_path)["sha256"] ==
      "33f5d1578c3a49f0a648624e2e5247c0fe14c2747a56d76462a4f642e3143f6d")
review_pin = root_admission["review"]
check("actual_root_review_pin", pin(review_pin["path"]) == review_pin
      and data(review_pin["path"])["source_review_passed"])
inventory_path = HERE / (PREFIX + "frozen-inventory-v3.json")
inventory = data(inventory_path)
for item in inventory["owned_files"]:
    check("frozen_owned_current_pin_" + Path(item["path"]).name, pin(item["path"]) == item)

cases = []
for card in (0, 3):
    label = f"sft31_current_attention_BF16_global_resume_20261010_gpu{card}_v3"
    folder = ROOT / "benchmarks/results/training_perf/gpu_queue/jobs" / label
    paths = dict(preparation=HERE / (PREFIX + f"preparation-gpu{card}-v3.json"),
                 AP=HERE / (PREFIX + f"admitted-plan-gpu{card}-v3.json"),
                 MF=HERE / (PREFIX + f"queue-manifest-gpu{card}-v3.json"),
                 job=folder / "job.json", launch=folder / "launch.json",
                 receipt=folder / "receipt.json", scalar_result=folder / "worker/BF16-precision-screen.json")
    prep, AP, MF, job, launch, receipt, result = (data(paths[n]) for n in paths)
    admitted = next(a for a in root_admission["admissions"] if a["card"] == card)
    check(f"actual_root_AP_MF_pin_{card}",
          pin(paths["AP"]) == admitted["AP"] and pin(paths["MF"]) == admitted["MF"]
          and MF == job and admitted["passed"])
    check(f"protected_exact_preparation_AP_{card}", not AP["default_off"] and AP["dispatch_allowed"]
          and set(AP) == set(prep) | {"root_source_admission"}
          and all(AP[k] == v for k,v in prep.items() if k not in ("default_off", "dispatch_allowed"))
          and AP["root_source_admission"] == review_pin and AP["precision_numerical_policy"] == policy)
    expected_registry = {**AP["source_sha256"], str(paths["preparation"]): pin(paths["preparation"])["sha256"],
                         str(paths["AP"]): pin(paths["AP"])["sha256"],
                         str(review_pin["path"]): review_pin["sha256"]}
    check(f"actual_job_launch_source_registry_{card}",
          job["source_sha256"] == launch["source_sha256"] == expected_registry
          and launch["job_sha256"] == pin(paths["job"])["sha256"])
    source_rows = []
    for path, digest in sorted(expected_registry.items()):
        current = pin(path)
        archived_path = folder / "sources" / digest
        archived = read(archived_path, source_archive=True)
        check(f"current_and_archived_exact_pin_{card}_{len(source_rows)}",
              current["sha256"] == hashlib.sha256(archived).hexdigest() == digest)
        source_rows.append(dict(path=path, bytes=current["bytes"], sha256=digest))
    check(f"archive_has_only_exact_unique_source_registry_{card}",
          {p.name for p in (folder / "sources").iterdir()} == set(expected_registry.values()))
    command = [str(folder / "worker") if s == "{output}" else s for s in AP["root_command"]]
    check(f"exact_runtime_launch_receipt_resources_{card}",
          job["label"] == label and job["gpus"] == receipt["gpus"] == launch["gpus"] == [card]
          and [str(folder / "worker") if s == "{output}" else s for s in job["command"]] == receipt["command"] == launch["command"] == command
          and launch["uuids"] == [AP["GPU"]["UUID"]]
          and launch["environment"]["CUDA_VISIBLE_DEVICES"] == AP["GPU"]["UUID"]
          and job["cpu_threads"] == job["worker_threads"] == len(launch["cores"]) == 1
          and job["max_ram_gib"] == 4 and job["timeout_seconds"] == 75
          and job["max_gpu_memory_mib"] == {str(card):4096}
          and job["max_artifact_bytes"] == 64 * 2**20)
    check(f"closed_C0_two_operations_cleanup_{card}", receipt["exit_code"] == 0
          and receipt["reason"] == "completed" and not receipt["timed_out"]
          and result["full_operations_completed"] == 2 and result["references_computed"] == 0
          and result["FP64_contractions"] == 0 and result["flags_restored"]
          and result["owned_allocator_cleanup_pass"] and result["final_allocator_bytes"] == 0
          and result["secondary_cleanup_errors"] == []
          and result["peak_allocator_bytes"] <= AP["cost"]["allocator_GiB"] * 2**30
          and result["whole_worker_seconds"] <= 60 and receipt["wall_seconds"] <= 75)
    check(f"single_global_BF16_variant_{card}", len(result["cases"]) == 1
          and result["cases"][0]["kind"] == "global"
          and len(result["cases"][0]["variants"]) == 1)
    variant = result["cases"][0]["variants"][0]
    strict = variant["strict_scope"]
    check(f"actual_BF16_dtype_and_strict_ledger_{card}", variant["precision"] == "BF16"
          and variant["actual_SDPA_dtype_ledger"] ==
          dict(forward_SDPA_BF16_calls=16, nested_SDPA_BF16_calls=4, incoming_VJP_BF16_hooks=4)
          and all(strict.get(k) == v for k,v in AP["actual_BF16_strict_runtime_guard_required"].items())
          and strict["completed"] and strict["source_inverse"]["whole_one_seam_inverse"]
          and strict["source_inverse"]["accumulator_device"] == "gpu"
          and not strict["source_inverse"]["complete_accumulators_staged_to_CPU_before_original_final_casts"]
          and variant["common_forward_and_VJP_precision_changed"]
          and variant["outer_forward_entry_code_preserved"])
    control_pin = next(c for c in AP["retained_V1_FP32_controls"] if c["GPU"] == card)["pins"]["result"]
    check(f"retained_control_pin_{card}", pin(control_pin["path"]) == control_pin)
    control_result = data(control_pin["path"])
    control = control_result["cases"][0]["variants"][0]
    metrics = {}
    for name, metric in variant["metrics"].items():
        screen = metric["predeclared_BF16_precision_screen"]
        cap = .01 if name == "Y" else .02
        calculated_pass = (screen["finite"] and screen["relative_L2"] <= cap
            and screen["coordinate_failures"] == screen["row_failures"] == screen["exact_zero_row_failures"] == 0)
        check(f"metadata_policy_consistent_{card}_{name}",
              screen["passed"] == calculated_pass and metric["legacy_1e6_pair_diagnostic_only"] is None
              and len(screen["first32_significant_coordinate_outliers"]) <= 32
              and all(o["abs_error"] > o["limit"] for o in screen["first32_significant_coordinate_outliers"])
              and all(math.isfinite(screen[k]) for k in ("relative_L2", "max_abs")))
        metrics[name] = dict(predeclared_BF16_precision_screen=screen,
                            legacy_reference_diagnostic=simple_metrics(metric["retained_FP32_reference_legacy_diagnostic"]),
                            repeat_diagnostic=simple_metrics(metric["repeat"]), output_digest_diagnostic=metric["SHA256"],
                            actual_FP32_pair_metric=None,
                            retained_V1_FP32_reference_diagnostic=simple_metrics(control["metrics"][name]["retained_FP32_reference_legacy_diagnostic"]))
    phases = variant["profile"]["phases"]
    control_phases = control["profile"]["phases"]
    comparison = {phase:dict(BF16_union_seconds=phases[phase]["GPU_kernel_and_transfer_union_seconds"],
                  retained_FP32_union_seconds=control_phases[phase]["GPU_kernel_and_transfer_union_seconds"],
                  diagnostic_ratio_FP32_over_BF16=control_phases[phase]["GPU_kernel_and_transfer_union_seconds"] /
                  phases[phase]["GPU_kernel_and_transfer_union_seconds"]) for phase in phases}
    cases.append(dict(GPU=card, UUID=AP["GPU"]["UUID"], capability=AP["GPU"]["capability"],
          pins={n:pin(p) for n,p in paths.items()}, source_registry_current_and_archive=source_rows,
          archive_root=str(folder/"sources"), runtime_dtype_ledger=variant["actual_SDPA_dtype_ledger"],
          strict_scope=strict, cleanup={k:result[k] for k in ("flags_restored","final_allocator_bytes",
                 "owned_allocator_cleanup_pass","secondary_cleanup_errors","peak_allocator_bytes")},
          completed_full_operations=2, scope=result["scope"], declared_qualification=result["qualification"],
          metrics=metrics, profiled_phases=phases, retained_V1_FP32_control=control_pin,
          diagnostic_phase_comparison=comparison,
          unprofiled_host_seconds_diagnostic=variant["unprofiled_host_seconds_diagnostic"],
          profiled_host_seconds_diagnostic=variant["profiled_host_seconds_diagnostic"],
          whole_worker_seconds=result["whole_worker_seconds"], receipt_wall_seconds=receipt["wall_seconds"],
          GPU_kernel_events=variant["profile"]["GPU_kernel_events"],
          GPU_transfer_events=variant["profile"]["GPU_transfer_events"],
          attention_kernel_metadata=[k for k in variant["profile"]["top_kernels"] if "fmha_" in k["name"]],
          trace_metadata_declared_unread=variant["trace"],
          board_energy_joules_diagnostic=variant["board_energy_joules"], energy_scope=variant["energy_scope"],
          same_productive_interval_energy_qualified=False,
          DRAM_bandwidth=None, PCIe_bandwidth=None, P2P_bandwidth=None))

reference_AP_path = HERE / "sft31-current-attention8-qualified-fixture-resume-20261009-operation-admitted-plan-v3.json"
reference_AP = data(reference_AP_path)
local_meta_pin = reference_AP["capture_join"]["metadata"]["local"]
check("original_local_metadata_AP_join", pin(local_meta_pin["path"]) == local_meta_pin)
local = data(local_meta_pin["path"])
producer_pin = data(HERE / (PREFIX + "preparation-gpu0-v3.json"))["retained_reference_producer"]
producer = data(producer_pin["path"])
local_reference = next(c["reference"] for c in producer["cases"] if c["kind"] == "local")
check("original_local_D256_geometry_and_scalar_contract",
      local["tensors"]["Q"]["shape"] == [1,32,1924,256]
      and local["tensors"]["K"]["shape"] == local["tensors"]["V"]["shape"] == [1,16,1924,256]
      and local["tensors"]["gO"]["shape"] == [1,1924,32,256]
      and local["groups"] == 2 and local["window"] == local["mask_window"] == 1024
      and local["scaling"] == 1 and local["dropout"] == 0 and local["module_is_causal"]
      and all(local["tensors"][n]["dtype"] == "torch.bfloat16" for n in ("Q","K","V","gO"))
      and local["batch_sha256"] == cases[0]["strict_scope"]["productive_step"]["batch_sha256"])
local_requirements = dict(metadata=local_meta_pin, original_reference_AP=pin(reference_AP_path),
    retained_reference_producer=producer_pin, retained_reference_declared_unread=local_reference,
    represented_payload_declared_unread=local["payload"],
    geometry={n:local["tensors"][n] for n in ("Q","K","V","gO")},
    scalars={n:local[n] for n in ("groups","window","scaling","dropout","mask_window","mask_length","module_is_causal")},
    root_admission_required=True, prepared_job=False,
    minimum_operations_per_card=2, proposed_cards=[0,3], worker_seconds=60, whole_job_seconds=75,
    hard_operation_calls_max_per_card=8,
    required_ledger=dict(forward_SDPA_BF16_calls=16,nested_SDPA_BF16_calls=4,incoming_VJP_BF16_hooks=4),
    source_changes_required=["Private local-only metadata/reference admission instead of global-only guard.",
        "Exact local label/scope and original sliding-window1024 contract.",
        "Same current R32 resident route, replicas1/groups2/D256, unchanged forward8 head grouping and reverse outer FP32 sums.",
        "Unchanged pre-output numerical screens; no new reference/control rerun without an independent reason.",
        "Actual local stride/represented-input/scalar/math joins before reference reuse; global results do not substitute."],
    conditional_value="Local D256 accounts for a separate operation geometry; global bulk improvement is promising but current tail failures require targeted cause/ablation review before integration.")

check("CPU45_CVDempty_math1_AS512", os.sched_getaffinity(0) == {45}
      and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
      and all(os.environ.get(n) == "1" for n in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"))
      and resource.getrlimit(resource.RLIMIT_AS)[0] == 512*2**20)
check("no_framework_or_GPU_import", not any(n == "torch" or n.startswith(("torch.","triton","numpy","safetensors")) for n in sys.modules))
check("CPU_reader_wall_RSS_bounds", time.monotonic()-START <= 90 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss <= 512*1024)
output = dict(status="CLOSED_V3_OPERATION_RUNTIME_PASSED_PRECISION_TAIL_SCREENS_HELD",
    created_UTC=datetime.now(timezone.utc).isoformat(), actual_root_admission=pin(root_admission_path),
    actual_root_review=review_pin, source_inventory=pin(inventory_path), numerical_policy=pin(policy_path),
    policy_unchanged=True, cases=cases, minimum_retained_local_screen_requirements=local_requirements,
    accuracy_decision="Bulk relative errors are promising; all four unchanged per-output precision screens fail coordinate outliers, and gQ also has substantial row/zero-row failures. No numerical qualification.",
    uncertainty=["FP32 reference is higher-precision storage/implementation, not an exact oracle; common-forward reference uncertainty and historical failures remain.",
       "Current metadata gives exact-zero-row failure counts but does not identify their row locations or absolute residual maxima.",
       "Quantiles are retained worker metadata, not recomputed from tensors.",
       "One unprofiled and one profiled operation; no ABBA or whole-learner timing. Source template sm80 is not physical card identity.",
       "NVML counter bracket includes observer/profiler overhead and lacks actual sample/counter timestamps/coverage for a common learner productive interval."],
    qualification={k:False for k in ("numerical","pilot","speedup","broader_quality","sustained_MFU")},
    checks=checks, reader=dict(CPU=45,math_threads=1,CVD="",AS_bytes=512*2**20,metadata_plaintext_source_bytes=read_bytes,
       elapsed_seconds=time.monotonic()-START,max_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
       framework_imports=0,GPU_calls=0,tensor_reference_raw_trace_archive_container_payload_reads=0,
       plain_source_snapshot_hash_reads=True,reference_reruns=0,FP64_contractions=0))
target=HERE/(PREFIX+"readout-v3.json")
check("new_readout_only", not target.exists())
target.write_text(json.dumps(output,indent=2,sort_keys=True)+"\n")
print(json.dumps(dict(output=pin(target),checks=len(checks),reader=output["reader"]),sort_keys=True))
