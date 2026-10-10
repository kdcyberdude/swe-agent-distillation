"""Bounded local scalar/source reader, default off; no framework or payload access."""
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import sys
import time

START = time.monotonic()
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = "sft31-current-attention-BF16-local-resume-20261010-"
GLOBAL_PREFIX = "sft31-current-attention-BF16-resume-20261010-"
MAX_BYTES = 16 * 2**20
SCAFFOLD = HERE / (GLOBAL_PREFIX + "readout-v3.py")
SCAFFOLD_SHA = "f97c94dd6b23d71ffa7521abab61b9273193590ab31121fdfc8deff16bddcbe1"
base = SCAFFOLD.read_bytes()
if hashlib.sha256(base).hexdigest() != SCAFFOLD_SHA:
    raise AssertionError("Frozen global reader source")
reads = {SCAFFOLD.resolve(): (base, dict(path=str(SCAFFOLD.resolve()), bytes=len(base),
    sha256=SCAFFOLD_SHA, source_snapshot=False))}
checks, read_bytes = {}, len(base)
# Exact pure helpers, with no original top-level global readout execution.
tree = ast.parse(base)
for name in ("check", "read", "pin", "data", "simple_metrics"):
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
    if len(nodes) != 1:
        raise AssertionError("One exact frozen reader helper")
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SCAFFOLD), "exec"), globals())

def resources():
    check("CPU45_CVDempty_math1_AS512", os.sched_getaffinity(0) == {45}
        and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and all(os.environ.get(n) == "1" for n in
            ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"))
        and resource.getrlimit(resource.RLIMIT_AS)[0] == 512*2**20)
    check("no_framework_or_GPU_import", not any(n == "torch" or
        n.startswith(("torch.", "triton", "numpy", "safetensors")) for n in sys.modules))
    check("CPU_reader_wall_RSS_bounds", time.monotonic()-START <= 90
        and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss <= 512*1024)

def row_diagnostics(screen, name, shape, tag):
    d = screen["row_diagnostics"]
    check(tag+"_declared_diagnostic_scope", d["diagnostic_only"] and
        not d["acceptance_thresholds_changed"] and d["max_retained_rows"] == 64)
    rows = d["retained_rows"]
    nrows = math.prod(shape[:-1])
    rowshape = shape[:-1]
    seqaxis = 1 if name == "Y" else 2
    axis = "query" if name in ("Y", "gQ") else "key"
    fields = ("reference_zero_rows", "reference_zero_failures",
        "reference_zero_first_position_rows", "reference_zero_first_position_failures",
        "reference_zero_other_position_rows", "reference_zero_other_position_failures")
    check(tag+"_bounded_counts", len(rows) <= 64 and all(type(d[k]) is int and
        0 <= d[k] <= nrows for k in fields)
        and d["reference_zero_rows"] == screen["exact_zero_rows"]
        and d["reference_zero_failures"] == screen["exact_zero_row_failures"]
        and d["reference_zero_first_position_rows"] + d["reference_zero_other_position_rows"] == d["reference_zero_rows"]
        and d["reference_zero_first_position_failures"] + d["reference_zero_other_position_failures"] == d["reference_zero_failures"]
        and d["reference_zero_first_position_failures"] <= d["reference_zero_first_position_rows"]
        and d["reference_zero_other_position_failures"] <= d["reference_zero_other_position_rows"]
        and d["sequence_axis"] == axis)
    seen, zeros, nonzeros = set(), [], []
    for i, r in enumerate(rows):
        c = r["row_coordinate"]
        check(tag+"_coordinate_"+str(i), len(c) == len(rowshape)
            and all(type(x) is int and 0 <= x < extent for x, extent in zip(c, rowshape))
            and tuple(c) not in seen and r["sequence_position"] == c[seqaxis]
            and r["sequence_axis"] == axis
            and type(r["reference_exact_zero"]) is bool and type(r["candidate_exact_zero"]) is bool)
        seen.add(tuple(c))
        norms = ("reference_row_L2", "candidate_row_L2", "error_row_L2", "max_absolute_residual")
        check(tag+"_finite_residuals_"+str(i), all(type(r[k]) in (float, int)
            and math.isfinite(r[k]) and r[k] >= 0 for k in norms))
        if r["reference_exact_zero"]:
            check(tag+"_zero_row_"+str(i), r["relative_row_L2"] is None
                and r["reference_row_L2"] == 0 and r["selection"] == "zero_reference")
            zeros.append(r)
        else:
            check(tag+"_nonzero_row_"+str(i), type(r["relative_row_L2"]) in (float, int)
                and math.isfinite(r["relative_row_L2"]) and r["relative_row_L2"] >= 0
                and r["selection"] == "worst_nonzero_relative")
            nonzeros.append(r)
    check(tag+"_bounded_priority_and_truncation", len(zeros) == min(32, d["reference_zero_rows"])
        and len(nonzeros) == min(32, nrows-d["reference_zero_rows"])
        and rows == zeros + nonzeros
        and sum(not r["candidate_exact_zero"] for r in zeros) == min(32, d["reference_zero_failures"])
        and [r["candidate_exact_zero"] for r in zeros] == sorted(r["candidate_exact_zero"] for r in zeros)
        and [r["relative_row_L2"] for r in nonzeros] == sorted(
            (r["relative_row_L2"] for r in nonzeros), reverse=True)
        and d["truncated_zero_reference_rows"] == (d["reference_zero_rows"] > len(zeros)))
    return d

def numerical_metrics(variant, meta, tag):
    check(tag+"_all_four_outputs", set(variant["metrics"]) == {"Y", "gQ", "gK", "gV"})
    output = {}
    for name, metric in variant["metrics"].items():
        s = metric["predeclared_BF16_precision_screen"]
        cap = .01 if name == "Y" else .02
        expected = s["finite"] and s["relative_L2"] <= cap and (
            s["coordinate_failures"] == s["row_failures"] == s["exact_zero_row_failures"] == 0)
        check(tag+"_unchanged_policy_"+name, s["passed"] == expected
            and metric["legacy_1e6_pair_diagnostic_only"] is None
            and len(s["first32_significant_coordinate_outliers"]) <= 32
            and all(o["abs_error"] > o["limit"] for o in s["first32_significant_coordinate_outliers"])
            and len(s["row_relative_L2_p50_p95_p99"]) == 3
            and all(math.isfinite(x) and x >= 0 for x in s["row_relative_L2_p50_p95_p99"])
            and s["row_relative_L2_p50_p95_p99"] == sorted(s["row_relative_L2_p50_p95_p99"])
            and all(math.isfinite(s[k]) for k in ("relative_L2", "max_abs")))
        shape = (meta["tensors"]["gO"]["shape"] if name == "Y" else
            meta["tensors"][name[1:]]["shape"])
        row_diagnostics(s, name, shape, tag+"_"+name)
        for o in s["first32_significant_coordinate_outliers"]:
            check(tag+"_outlier_coordinate_"+name+"_"+str(o["coordinate"]),
                len(o["coordinate"]) == len(shape)
                and all(type(x) is int and 0 <= x < e for x,e in zip(o["coordinate"],shape)))
        output[name] = dict(predeclared_BF16_precision_screen=s,
            legacy_reference_diagnostic=simple_metrics(metric["retained_FP32_reference_legacy_diagnostic"]),
            repeat_diagnostic=simple_metrics(metric["repeat"]), output_digest_diagnostic=metric["SHA256"],
            actual_FP32_pair_metric=None)
    return output

def run(root_path, root_sha):
    resources()
    check("actual_readout_not_already_frozen", not (HERE/(PREFIX+"readout-actual-v1.json")).exists())
    root_path = Path(root_path).resolve()
    check("exact_root_actual_admission_path", root_path == HERE/(PREFIX+"root-actual-admission-v1.json"))
    admission = data(root_path)
    check("actual_root_admission_pin_passed", len(root_sha) == 64
        and pin(root_path)["sha256"] == root_sha and admission["passed"])
    review = admission["review"]
    check("actual_root_review_pin_passed", pin(review["path"]) == review
        and data(review["path"])["source_review_passed"])
    invpath = HERE/(PREFIX+"inventory-v1.json")
    check("exact_frozen_local_inventory", pin(invpath)["sha256"] ==
        "7b1e52112dff34fcf28197b9c21e364012c51374f7a8620cc038d28d3b72622e")
    inventory = data(invpath)
    for item in inventory["files"].values():
        check("frozen_local_current_"+Path(item["path"]).name, pin(item["path"]) == item)
    policy = data(inventory["unchanged_numerical_policy"]["path"])
    check("original_precision_policy_unchanged", pin(inventory["unchanged_numerical_policy"]["path"]) ==
        inventory["unchanged_numerical_policy"] and not policy["new_candidate_outputs_seen"])
    extra = data(inventory["files"]["extra-row-diagnostics-policy-v1.json"]["path"])
    check("predeclared_local_row_policy", not extra["local_outputs_seen"] and extra["diagnostic_only"]
        and not extra["acceptance_thresholds_changed"] and extra["max_retained_rows_per_output"] == 64)
    cases = []
    for card in (0,3):
        prep_path = HERE/(PREFIX+f"preparation-gpu{card}-v1.json")
        prep = data(prep_path)
        label = prep["job_label"]; folder = ROOT/"benchmarks/results/training_perf/gpu_queue/jobs"/label
        paths = dict(preparation=prep_path, AP=HERE/(PREFIX+f"admitted-plan-gpu{card}-v1.json"),
            MF=HERE/(PREFIX+f"queue-manifest-gpu{card}-v1.json"), job=folder/"job.json",
            launch=folder/"launch.json", receipt=folder/"receipt.json",
            scalar_result=folder/"worker/BF16-precision-screen.json")
        AP, MF, job, launch, receipt, result = (data(paths[n]) for n in
            ("AP","MF","job","launch","receipt","scalar_result"))
        admitted = next(a for a in admission["admissions"] if a["card"] == card)
        check(f"actual_root_AP_MF_pin_{card}", admitted["passed"] and
            pin(paths["AP"]) == admitted["AP"] and pin(paths["MF"]) == admitted["MF"] and MF == job)
        check(f"protected_exact_preparation_AP_{card}", not AP["default_off"] and AP["dispatch_allowed"]
            and set(AP) == set(prep) | {"root_source_admission"}
            and all(AP[k] == v for k,v in prep.items() if k not in ("default_off","dispatch_allowed"))
            and AP["root_source_admission"] == review and AP["precision_numerical_policy"] == policy
            and AP["extra_row_diagnostics_policy"] == extra)
        registry = {**AP["source_sha256"],str(prep_path):pin(prep_path)["sha256"],
            str(paths["AP"]):pin(paths["AP"])["sha256"],review["path"]:review["sha256"]}
        check(f"exact_actual_source_registry_{card}", job["source_sha256"] == launch["source_sha256"] == registry
            and launch["job_sha256"] == pin(paths["job"])["sha256"])
        source_rows = []
        for source,digest in sorted(registry.items()):
            current = pin(source)
            archived = read(folder/"sources"/digest, source_archive=True)
            check(f"actual_current_archived_source_{card}_{len(source_rows)}",
                current["sha256"] == hashlib.sha256(archived).hexdigest() == digest)
            source_rows.append(current)
        check(f"exact_plain_source_archive_set_{card}",
            {p.name for p in (folder/"sources").iterdir()} == set(registry.values()))
        command = [str(folder/"worker") if s == "{output}" else s for s in AP["root_command"]]
        check(f"closed_exact_UUID_launch_resources_{card}", job["label"] == receipt["label"] == label
            and job["gpus"] == receipt["gpus"] == launch["gpus"] == [card]
            and [str(folder/"worker") if s == "{output}" else s for s in job["command"]] ==
                receipt["command"] == launch["command"] == command
            and launch["uuids"] == [AP["GPU"]["UUID"]]
            and launch["environment"]["CUDA_VISIBLE_DEVICES"] == AP["GPU"]["UUID"]
            and job["cpu_threads"] == job["worker_threads"] == len(launch["cores"]) == 1
            and job["max_ram_gib"] == 4 and job["timeout_seconds"] == 75
            and job["max_gpu_memory_mib"] == {str(card):4096} and job["max_artifact_bytes"] == 64*2**20
            and type(receipt["exit_code"]) is int and type(receipt["timed_out"]) is bool
            and isinstance(receipt["reason"],str) and isinstance(receipt["finished_utc"],str))
        meta_pin = AP["metadata"]["local"]; meta = data(meta_pin["path"])
        original = data(AP["original_reference_AP"]["path"])
        producer = data(AP["retained_reference_producer"]["path"])
        reference = AP["retained_references"]["local"]
        check(f"exact_original_local_reference_contract_{card}", pin(meta_pin["path"]) == meta_pin
            and original["capture_join"]["metadata"]["local"] == meta_pin
            and original["numerical_policy"] == AP["reference_numerical_policy"]
            and next(c["reference"] for c in producer["cases"] if c["kind"] == "local") == reference
            and producer["owned_allocator_cleanup_pass"] and producer["numerical_qualified"] is False
            and meta["payload"] == AP["represented_input_contract"]["fixture"]
            and meta["tensors"] == AP["represented_input_contract"]["tensors"]
            and meta["groups"] == 2 and meta["window"] == meta["mask_window"] == 1024
            and meta["scaling"] == 1 and meta["dropout"] == 0 and meta["module_is_causal"])
        lease_fds = result.get("lease_FDs")
        runtime = dict(closed_C0=receipt["exit_code"] == 0 and receipt["reason"] == "completed" and not receipt["timed_out"],
            two_operations=result.get("full_operations_completed") == 2,
            original_reference_no_FP64=result.get("references_computed") == result.get("FP64_contractions") == 0,
            lease_FDs_retained=isinstance(lease_fds,list) and len(lease_fds) == 2
                and all(type(fd) is int and fd >= 0 for fd in lease_fds) and len(set(lease_fds)) == 2,
            cleanup=result.get("flags_restored") is True and result.get("owned_allocator_cleanup_pass") is True
                and result.get("final_allocator_bytes") == 0 and result.get("secondary_cleanup_errors") == [],
            worker_resource_caps=result.get("peak_allocator_bytes",math.inf) <= 3*2**30
                and result.get("whole_worker_seconds",math.inf) <= 60 and receipt["wall_seconds"] <= 75)
        variants = [v for c in result.get("cases",[]) for v in c.get("variants",[])]
        runtime["single_local_BF16_variant"] = (len(result.get("cases",[])) == 1 and
            result["cases"][0]["kind"] == "local" and len(variants) == 1 and variants[0]["precision"] == "BF16")
        variant = variants[0] if runtime["single_local_BF16_variant"] else None
        metrics, strict, phases = {}, None, None
        if variant is not None:
            strict = variant["strict_scope"]; phases = variant["profile"]["phases"]
            runtime["BF16_dtype_ledger"] = variant["actual_SDPA_dtype_ledger"] == dict(
                forward_SDPA_BF16_calls=16,nested_SDPA_BF16_calls=4,incoming_VJP_BF16_hooks=4)
            runtime["strict_source_flags_counts"] = (all(strict.get(k) == v for k,v in
                AP["actual_BF16_strict_runtime_guard_required"].items()) and strict["completed"]
                and strict["source_inverse"] == inventory["actual_scalar_strict_scope"]["source_inverse"]
                and strict["mode"] == "candidate" and strict["rank"] == card
                and strict["productive_step"]["batch_sha256"] == meta["batch_sha256"]
                and strict["productive_step"]["initial_adapter_sha256"] == meta["initial_adapter_sha256"]
                and strict["productive_step"]["global_target_tokens"] == meta["global_target_tokens"]
                and strict["source_inverse"]["whole_one_seam_inverse"]
                and strict["source_inverse"]["accumulator_device"] == "gpu"
                and not strict["source_inverse"]["complete_accumulators_staged_to_CPU_before_original_final_casts"]
                and variant["common_forward_and_VJP_precision_changed"] and variant["outer_forward_entry_code_preserved"])
            metrics = numerical_metrics(variant,meta,"actual_"+str(card))
        else:
            runtime["BF16_dtype_ledger"] = runtime["strict_source_flags_counts"] = False
        control = AP["retained_native_local_control"]
        join = data(AP["retained_native_local_control_join"]["path"])
        check(f"retained_native_local_scalar_control_join_{card}", control in join["cases"]
            and control["GPU"] == card and control["original_metadata"] == meta_pin
            and control["original_reference"] == reference and control["current_c98_R32_GPU_return_compatible"]
            and control["fresh_BF16_performance_comparison_qualified"] is False)
        cases.append(dict(GPU=card,UUID=AP["GPU"]["UUID"],capability=AP["GPU"]["capability"],
            pins={n:pin(p) for n,p in paths.items()},source_registry_current_and_archive=source_rows,
            archive_root=str(folder/"sources"),runtime_guards=runtime,runtime_all_passed=all(runtime.values()),
            lease_FDs=lease_fds,lease_scope="Inherited lease FD guards from exact worker source plus exact UUID launch; no live lease availability assertion.",
            completed_full_operations=result.get("full_operations_completed"),
            primary_error=result.get("primary_error"),secondary_cleanup_errors=result.get("secondary_cleanup_errors"),
            cleanup={k:result.get(k) for k in ("flags_restored","owned_allocator_cleanup_pass","final_allocator_bytes","peak_allocator_bytes")},
            strict_scope=strict,runtime_dtype_ledger=None if variant is None else variant["actual_SDPA_dtype_ledger"],
            metrics=metrics,profiled_phases=phases,
            profile_metadata=None if variant is None else {k:variant["profile"][k] for k in
                ("GPU_kernel_events","GPU_transfer_events","top_kernels")},
            unprofiled_host_seconds_diagnostic=None if variant is None else variant["unprofiled_host_seconds_diagnostic"],
            profiled_host_seconds_diagnostic=None if variant is None else variant["profiled_host_seconds_diagnostic"],
            whole_worker_seconds=result.get("whole_worker_seconds"),receipt_wall_seconds=receipt["wall_seconds"],
            historical_native_local_scalar_control=control,
            performance_comparison="Historical exact-source/represented-input native local scalar timing remains provisional; no fresh controlled pair.",
            reference_declared_unread=reference,fixture_declared_unread=meta["payload"],
            trace_metadata_declared_unread=None if variant is None else variant["trace"],
            board_energy_joules_diagnostic=None if variant is None else variant["board_energy_joules"],
            energy_scope=None if variant is None else variant["energy_scope"],
            same_productive_interval_energy_qualified=False,DRAM_bandwidth=None,PCIe_bandwidth=None,P2P_bandwidth=None,
            scope=result.get("scope"),declared_qualification=result.get("qualification")))
    resources()
    out = dict(status="CLOSED_LOCAL_BF16_OPERATION_ALL_QUALIFICATION_HELD",
        created_UTC=datetime.now(timezone.utc).isoformat(),actual_root_admission=pin(root_path),actual_root_review=review,
        source_inventory=pin(invpath),reader_source=pin(__file__),frozen_global_reader_scaffold=pin(SCAFFOLD),
        numerical_policy=inventory["unchanged_numerical_policy"],
        extra_row_diagnostics_policy=inventory["files"]["extra-row-diagnostics-policy-v1.json"],policy_unchanged=True,
        cases=cases,qualification={k:False for k in ("numerical","pilot","speedup","broader_quality","sustained_MFU")},
        uncertainty=["Row locations and residuals are retained scalar metadata; no tensor/reference recomputation.",
            "Independent analytic FP32 is higher storage precision, with original reference and common-forward uncertainty; historical failures remain.",
            "Exact-zero rows are assessed under unchanged policy; first-position and other near-cancel/saturated rows are reported separately without assuming causes.",
            "One first/setup and one profiled BF16 operation/card; historical native timings are not a fresh controlled comparison.",
            "Board counter bracket lacks common productive sample/counter timestamps and coverage; same-interval energy unknown.",
            "Operation metadata does not qualify whole-learner quality or >=25% useful MFU over >=600 continuous productive seconds."],
        checks=checks,reader=dict(CPU=45,math_threads=1,CVD="",AS_bytes=512*2**20,
            metadata_plaintext_source_bytes=read_bytes,elapsed_seconds=time.monotonic()-START,
            max_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,framework_imports=0,GPU_calls=0,
            tensor_reference_raw_trace_archive_container_payload_reads=0,plain_source_snapshot_hash_reads=True,
            reference_reruns=0,FP64_contractions=0))
    target = HERE/(PREFIX+"readout-actual-v1.json")
    check("new_local_actual_readout_only", not target.exists())
    target.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")
    print(json.dumps(dict(output=pin(target),checks=len(checks),runtime_passed=[c["runtime_all_passed"] for c in cases],
        reader=out["reader"]),sort_keys=True))

def prove():
    resources()
    # Scalar descriptors exercise exact coordinate/priority checks, no observed output.
    zero = dict(row_coordinate=[0,0,0],sequence_position=0,sequence_axis="query",
        reference_exact_zero=True,candidate_exact_zero=False,reference_row_L2=0.0,candidate_row_L2=0.001,
        error_row_L2=0.001,max_absolute_residual=0.001,relative_row_L2=None,selection="zero_reference")
    nonzero = dict(row_coordinate=[0,1,0],sequence_position=1,sequence_axis="query",
        reference_exact_zero=False,candidate_exact_zero=False,reference_row_L2=1.0,candidate_row_L2=1.01,
        error_row_L2=0.01,max_absolute_residual=0.01,relative_row_L2=0.01,selection="worst_nonzero_relative")
    diagnostic = dict(diagnostic_only=True,acceptance_thresholds_changed=False,max_retained_rows=64,
        retained_rows=[zero,nonzero],reference_zero_rows=1,reference_zero_failures=1,
        reference_zero_first_position_rows=1,reference_zero_first_position_failures=1,
        reference_zero_other_position_rows=0,reference_zero_other_position_failures=0,
        sequence_axis="query",truncated_zero_reference_rows=False)
    screen = dict(row_diagnostics=diagnostic,exact_zero_rows=1,exact_zero_row_failures=1)
    row_diagnostics(screen,"Y",[1,2,1,256],"scalar_good")
    for mutation in ("duplicate","sequence","relative"):
        bad = json.loads(json.dumps(screen))
        if mutation == "duplicate":
            bad["row_diagnostics"]["retained_rows"][1]["row_coordinate"] = [0,0,0]
        elif mutation == "sequence":
            bad["row_diagnostics"]["retained_rows"][0]["sequence_position"] = 1
        else:
            bad["row_diagnostics"]["retained_rows"][0]["relative_row_L2"] = 0.0
        try:
            row_diagnostics(bad,"Y",[1,2,1,256],"scalar_bad_"+mutation)
        except AssertionError:
            checks["rejected_scalar_"+mutation] = True
        else:
            raise AssertionError("Reject scalar malformed diagnostics")
    check("source_is_explicitly_readout_only", "def run(root_path, root_sha):" in Path(__file__).read_text())
    resources()
    target = HERE/(PREFIX+"readout-preparation-proof-v1.json")
    check("new_preparation_proof_only", not target.exists())
    result = dict(passed=True,checks=checks,actual_local_outputs_read=False,current_archive_hash_passes=0,
        reader_source=pin(__file__),frozen_global_reader_scaffold=pin(SCAFFOLD),GPU_calls=0,framework_imports=0,
        tensor_reference_raw_trace_archive_container_payload_reads=0,source_metadata_bytes=read_bytes,
        elapsed_seconds=time.monotonic()-START,max_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        CPU=45,CVD="",math_threads=1,AS_bytes=512*2**20,qualification={k:False for k in ("numerical","speedup","pilot","sustained_MFU")})
    target.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    print(json.dumps(dict(proof=pin(target),checks=len(checks),source_metadata_bytes=read_bytes,
        GPU_calls=0,current_archive_hash_passes=0),sort_keys=True))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run",action="store_true")
    parser.add_argument("--prove",action="store_true")
    parser.add_argument("--root-admission")
    parser.add_argument("--root-admission-sha256")
    args = parser.parse_args()
    if args.run:
        if args.prove or not args.root_admission or not args.root_admission_sha256:
            parser.error("Actual readout requires exact root receipt path and SHA; no proof mode.")
        run(args.root_admission,args.root_admission_sha256)
    elif args.prove:
        prove()
    else:
        print(json.dumps(dict(default_off=True,actual_readout=False,GPU_calls=0,framework_imports=0)))
