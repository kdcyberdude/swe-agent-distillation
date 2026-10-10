"""Append-only CPU scalar chronology/retained runtime reader; default off."""
import argparse
import ast
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import pathlib
import resource
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
COST = {"CPU": 45, "math_threads": 1, "RAM_bytes": 512 * 2**20, "wall_seconds": 120,
        "source_metadata_bytes": 128 * 2**20, "scalar_file_bytes": 8 * 2**20,
        "report_bytes": 2 * 2**20, "tensor_payload_bytes": 0, "raw_trace_bytes": 0}
FIELDS = ["sequence", "kind", "CPU_phase", "repetition", "batch", "layer", "raw_stem", "nested_depth", "exception_type"]
PHASES = [(0, "forward"), (0, "backward"), (1, "forward"), (1, "backward")]
QUALIFICATION = dict.fromkeys(("numerical", "pilot", "broader_quality", "performance", "sustained", "hardware_limit"), False)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique(pairs):
    out = {}
    for key, value in pairs:
        require(key not in out, "Duplicate JSON key")
        out[key] = value
    return out


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class Metadata:
    def __init__(self):
        self.bytes, self.cache, self.pins = 0, {}, {}
    def read(self, path, expected=None, *, scalar=False):
        path = Path(path).resolve(); key = str(path)
        require(path.is_relative_to(ROOT) and path.suffix in (".json", ".py")
                and "trace" not in path.name.lower(), "Named local JSON/source only; no tensors or traces")
        if key not in self.cache:
            before = path.stat()
            require(before.st_size <= (COST["scalar_file_bytes"] if scalar else 4 * 2**20), "Single source/metadata bound")
            self.bytes += before.st_size
            require(self.bytes <= COST["source_metadata_bytes"], "Total source/metadata read budget")
            raw = path.read_bytes(); after = path.stat()
            require((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) ==
                    (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns), "Evidence changed during read")
            self.pins[key] = {"path": key, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
            value = json.loads(raw, object_pairs_hook=unique) if path.suffix == ".json" else raw.decode()
            if not scalar:
                self.cache[key] = value
        else:
            value = self.cache[key]
        if expected:
            require(self.pins[key]["sha256"] == expected["sha256"]
                    and ("bytes" not in expected or self.pins[key]["bytes"] == expected["bytes"]), "Exact retained evidence pin")
        return value
    def pinned(self, ref):
        return self.read(ref["path"], ref)


def chronology(record, rank, stems):
    """CPU dispatch intervals only; no assumptions about CUDA completion."""
    events = record.get("events", [])
    require(isinstance(events, list) and len(events) <= 50000 and record["event_fields"] == FIELDS,
            "Exact bounded scalar event format")
    stack, markers, exceptions, phases, defects = [], [], Counter(), {}, []
    for seq, row in enumerate(events):
        require(isinstance(row, list) and len(row) == 9 and row[0] == seq, "Actual contiguous event sequence")
        _, kind, phase, repetition, batch, layer, stem, depth, error = row
        require(type(depth) is int and depth >= 0 and (error is None or isinstance(error, str)), "Scalar nesting/exception fields")
        if kind == "install":
            require(seq == 0 and phase == "ready" and repetition is None and batch is None
                    and layer is None and stem is None and depth == 0, "Initial actual observer installation event")
            continue
        require(type(repetition) is int and (repetition, phase) in PHASES and type(batch) is int and batch == 0,
                "Only original warmup/productive phase and batch0")
        key = f"{repetition}:{phase}"
        info = phases.setdefault(key, {"uses": [], "frontiers": {}, "counts": Counter(), "overlaps": []})
        info["counts"][kind] += 1
        if kind == "phase":
            require(not stack and depth == 0 and layer is None and stem is None, "Phase boundary outside all observed consumers")
            markers.append((repetition, phase)); continue
        require(markers and markers[-1] == (repetition, phase), "Access follows its actual current phase marker")
        require(type(layer) is int and 0 <= layer < 60 and isinstance(kind, str)
                and kind in {base + ending for base in ("layer", "raw", "prepared", "VJP") for ending in ("_begin", "_end")},
                "Actual known layer/access/VJP event")
        base, ending = kind.rsplit("_", 1)
        require(base != "VJP" or phase == "backward", "Private VJP only within actual backward phase")
        require((stem is None if base == "layer" else stem in stems and stems[stem] == layer), "Actual retained raw stem/layer join")
        frontier = info["frontiers"].setdefault(layer, {"first_event": seq, "last_event": seq, "raw_begin": 0,
                  "prepared_begin": 0, "VJP_begin": 0, "layer_begin": 0})
        frontier["last_event"] = seq
        if ending == "begin":
            require(depth == len(stack), "Begin-event exact nested depth")
            if any(old[2] != layer for old in stack) and len(info["overlaps"]) < 16:
                info["overlaps"].append({"sequence": seq, "new_layer": layer, "open_other_layers": sorted({old[2] for old in stack if old[2] != layer})})
            if not info["uses"] or info["uses"][-1] != layer:
                info["uses"].append(layer)
            frontier[kind] += 1
            stack.append((key, base, layer, stem))
        else:
            require(stack and stack[-1] == (key, base, layer, stem), "Exact matching nested end event")
            stack.pop(); require(depth == len(stack), "End-event exact nested depth")
        if error:
            exceptions[error] += 1
            if error != "_StopRecomputationError":
                defects.append({"sequence": seq, "exception_type": error})
    observer_clean = record.get("schema") == "sft31_scalar_layer_protocol_inventory_v2" and record.get("rank") == rank
    observer_clean = observer_clean and record.get("completed_training_export") is True and record.get("owned_methods_and_private_class_restored") is True
    observer_clean = observer_clean and record.get("event_cap") == 50000 and record.get("event_cap_reached") is False
    observer_clean = observer_clean and not record.get("live_frames_at_cleanup") and not record.get("ownership_errors") and not record.get("cleanup_errors")
    observer_clean = observer_clean and all(record.get(k) == 0 for k in ("new_tensor_reads_or_copies", "new_GPU_synchronizations", "module_full_backward_hooks_installed"))
    complete = observer_clean and markers == PHASES and not stack and not defects
    summaries, vectors, contradicted = {}, {}, False
    for key, info in phases.items():
        expected = list(range(60)) if key.endswith("forward") else list(range(59, -1, -1))
        uses, frontier = info["uses"], info["frontiers"]
        vectors[key] = uses
        monotonic = all(a < b for a, b in zip(uses, uses[1:])) if key.endswith("forward") else all(a > b for a, b in zip(uses, uses[1:]))
        overlap = bool(info["overlaps"])
        interval_overlap = [{"previous_layer": a, "next_layer": b, "previous_last_event": frontier[a]["last_event"],
                             "next_first_event": frontier[b]["first_event"]} for a, b in zip(expected, expected[1:])
                            if a in frontier and b in frontier and frontier[a]["last_event"] >= frontier[b]["first_event"]]
        contradicted = contradicted or not monotonic or overlap or bool(interval_overlap)
        summaries[key] = {"collapsed_bucket_order": uses[:128], "collapsed_bucket_count": len(uses),
            "collapsed_bucket_order_sha256_diagnostic": digest(uses), "exact_expected60_order": uses == expected,
            "frontiers": frontier, "event_counts": dict(info["counts"]), "open_other_layer_examples": info["overlaps"],
            "overlapping_layer_interval_examples": interval_overlap[:16]}
    exact = len(phases) == 4 and all(x["exact_expected60_order"] for x in summaries.values())
    compatible = False if contradicted else (True if complete and exact else None)
    return {"rank": rank, "event_count": len(events), "observer_clean": observer_clean,
            "complete_chronology": complete, "phase_markers": markers, "phase_summaries": summaries,
            "exception_types": dict(exceptions), "unexpected_exception_examples": defects[:16],
            "unmatched_frames": stack[:16], "proposed_single_bucket_CPU_order_compatible": compatible,
            "prepared_callback_coverage": "unknown: native._native_prepared retains original bound method; instance wrapper may not observe it",
            "qualification": QUALIFICATION}, vectors


def runtime(review, meta, prep, plan, manifest, job):
    outer, receipt = meta.read(job / "launch.json"), meta.read(job / "receipt.json")
    require(meta.read(job / "job.json") == manifest and outer["job_sha256"] == review["GPU_MF"]["sha256"]
            and outer["source_sha256"] == manifest["source_sha256"], "Actual immutable outer manifest/launch")
    expected = [x.replace("{output}", str(job / "worker")) for x in manifest["command"]]
    admission = meta.pinned(review["source_admission"])
    require(admission["passed"] is True and admission["AP"] == review["GPU_AP"] and admission["MF"] == review["GPU_MF"]
            and admission["source_count"] == len(manifest["source_sha256"]) and admission["expanded_command"] == expected,
            "Reuse exact closed actual source/namespace/expanded-command admission")
    require(outer["command"] == receipt["command"] == expected and receipt["label"] == manifest["label"] == job.name
            and manifest["kind"] == "diagnostic" and manifest["diagnostic_timing"] is True
            and manifest["gpus"] == outer["gpus"] == receipt["gpus"] == list(range(6))
            and manifest["cpu_threads"] == 24 and manifest["worker_threads"] == 4
            and manifest["max_ram_gib"] == 180 and manifest["timeout_seconds"] == 300
            and manifest["max_gpu_memory_mib"] == plan["budget"]["GPU_memory_MiB"], "Actual exclusive0..5 CPU24/math4/caps")
    require(receipt["exit_code"] == 0 and receipt["reason"] == "completed" and not receipt.get("timed_out")
            and not receipt.get("resource_violation") and 0 < receipt["wall_seconds"] <= 300, "Bounded actual C0 completion")
    closed = meta.pinned(review["runtime_source_archive_integrity_closure"])
    require(closed["schema"] == "root_actual_inventory_runtime_source_archive_integrity_closure_v1" and closed["passed"] is True
            and closed["job_label"] == job.name and closed["AP"] == review["GPU_AP"] and closed["MF"] == review["GPU_MF"]
            and closed["actual_receipt"] == meta.pins[str(job / "receipt.json")]
            and closed["source_registry_sha256"] == digest(manifest["source_sha256"])
            and closed["current_and_archived_sources_closed"] is True
            and closed["source_and_scalar_integrity_closed"] is True
            and closed["all6_producer_finite_and_Adamstep1_export_contract_closed"] is True
            and closed["all6_initial_state_reused_or_verified"] is True,
            "Reuse closed source/scalar and producer finite220 Adam1 contract; no fresh tensor scan")
    active = job / "worker/candidate"
    inner, child, config, result, summary = [meta.read(path) for path in
        (active / "launch.json", active / "receipt.json", active / "config.json", active / "result.json", job / "worker/result.json")]
    expected_child = [x.replace("{child_output}", str(active)) for x in plan["held_commands"]["child"]]
    require(inner["command"] == child["command"] == expected_child and child["exit_code"] == 0
            and inner["controller_pid"] == outer["pid"] and config["outer_job"] == str(job)
            and config["outer_plan_sha256"] == inner["outer_plan_sha256"] == child["plan_SHA256"] == review["GPU_AP"]["sha256"]
            and result["uuids"] == inner["uuids"] == outer["uuids"] == plan["GPU_UUIDs"], "Actual all6 child/UUID/plan joins")
    require(summary["status"] == "LAYER_PROTOCOL_INVENTORY_UPDATE1_COMPLETE_QUALIFICATION_HELD"
            and summary["productive_Adam_updates"] == 1 and summary["warmup_reset_preserved"]
            and result["world_size"] == 6 and result["model"] == "31b" and result["workload"] == "SFT"
            and result["trajectory"] and result["profiled_repetition"] is None
            and result["measured_loop"]["updates"] == 1 and result["measured_loop"]["input_tokens"] == 9581
            and result["measured_loop"]["target_tokens"] == 417, "Genuine original warm/reset/Adam1; no speed promotion")
    reference = meta.pinned(review["earned_update1_reference_result"])
    require(result["measurement_scope"] == reference["measurement_scope"] and result["inputs_sha256"] == reference["inputs_sha256"]
            and result["source_sha256"] == plan["selected_worker_sha256"]
            and result["checkpoint_header_sha256"] == plan["checkpoint_identity"]["header_sha256"], "Same retained fixture/objective/checkpoint")
    provider = meta.pinned(review["lease_provider"])
    node = next(x for x in ast.parse(provider).body if isinstance(x, ast.FunctionDef) and x.name == "validate_witness")
    env = {"ROOT": ROOT, "JOB": job, "MF_SHA": review["GPU_MF"]["sha256"], "require": require, "pathlib": pathlib}
    exec(compile(ast.Module(body=[node], type_ignores=[]), review["lease_provider"]["path"], "exec"), env)
    ranks = []
    for rank in range(6):
        actual = result["per_rank"][rank]
        run, startup, boot, attention, raw, grouped = [meta.read(active / name) for name in
            (f"packed-retention-rank{rank}.json", f"lease-startup-rank{rank}.json", f"rank{rank}.boot.json",
             f"GPU-accum-update1-backward-rank{rank}.json", f"raw-resident-route-rank{rank}.json", f"GPU-accum-update1-grouped-binding-rank{rank}.json")]
        require(run["rank"] == startup["rank"] == boot["rank"] == actual["rank"] == rank
                and run["completed"] and run["Torch_threads"] == 4
                and run["endpoint_updates"] == startup["endpoint_updates"] == 1
                and run["entry_sha256"] == startup["entry_sha256"] == plan["source_sha256"][expected_child[4]]
                and run["executed_SFT_source_sha256"] == closed["executed_training_source_sha256"]
                and run["source_sha256"] == plan["source_sha256"] and run["plan_sha256"] == review["GPU_AP"]["sha256"]
                and run["actual_UUID"].removeprefix("GPU-").lower() == plan["GPU_UUIDs"][rank].removeprefix("GPU-").lower(),
                "Actual rank source, UUID, thread and endpoint")
        require(run["queue_ancestor_lease_witness"] == startup["queue_ancestor_lease_witness"] and boot["token"] == config["token"], "Actual retained ancestor witness/boot")
        env["validate_witness"](run["queue_ancestor_lease_witness"], boot, inner, outer, plan, {p: row["sha256"] for p, row in meta.pins.items()})
        require(actual["initial_adapter_sha256"] == reference["per_rank"][rank]["initial_adapter_sha256"]
                and actual["parameter_names"] == reference["per_rank"][rank]["parameter_names"]
                and len(actual["parameter_names"]) == 220 and len(actual["rows"]) == 2, "Actual original initial220/reference names")
        for i, row in enumerate(actual["rows"]):
            require(row["repetition"] == i and row["warmup"] is (i == 0) and row["batch_index"] == 0
                    and row["optimizer_step"] == 1 and row["batch_sha256"] == plan["GPU_accum_full_update1"]["schedule"]["batch_sha256"][0]
                    and row["global_input_tokens"] == 9581 and row["global_target_tokens"] == 417
                    and math.isfinite(row["global_loss_contribution"]) and 0 < row["adapter_grad_norm"] < math.inf,
                    "Actual warm0 reset and finite genuine Adam1 row")
        require(attention["completed_update1_export"] and attention["all_owned_class_and_flags_restored"]
                and not attention["cleanup_errors"] and not attention["primary_failure_retained"]
                and len(attention["strict_scopes"]) == 1 and run["original_native_methods_restored"], "Actual original attention cleanup")
        strict = attention["strict_scopes"][0]
        require(strict["strict_region_counts"] == {"warmup": 120, "productive": 120}
                and strict["regions_restored_before_accumulation"] == 240
                and strict["complete_backward_calls"] == strict["False5_complete_backward_returns"] == 120
                and strict["registry_restored"] and strict["native_class_unchanged"] and strict["class_backward_restored"]
                and strict["source_inverse"]["accumulator_device"] == "gpu"
                and strict["source_inverse"]["candidate_source_path"] == plan["GPU_accum_full_update1"]["candidate"]["path"]
                and strict["flags_final"] == run["final_flags"] == [False] * 5 and not strict["cleanup_errors"], "Actual120/120/240/False5/class/registry")
        cache, stats, reuse = run["original_native_final_cache"], raw["stats"], grouped["stats"]
        require(cache["GPU_current_layer_bytes"] == cache["CPU_input_layout_bytes"] == cache["GPU_projection_entries"] == 0
                and raw["completed"] and stats["native_removed"] == 410 and stats["FSDP_native_weights"] == 0
                and stats["trainable_parameter_objects"] == 220 and stats["owned_raw_released"] and stats["methods_restored"]
                and grouped["completed"] and reuse["MLP_methods_restored"] and reuse["reuse"]["methods_restored"]
                and reuse["reuse"]["retained_cache_empty_after_close"], "Actual raw/grouped/native cleanup")
        cap = (plan["budget"]["GPU_memory_MiB"][str(rank)] - 1024) * 2**20
        require(run["allocator_cap_bytes"] == cap and 0 < run["peak_allocated_bytes"] <= run["peak_reserved_bytes"] <= cap
                and run["peak_RSS_bytes"] <= 180 * 2**30, "Actual per-rank allocation/RSS caps")
        ranks.append({"rank": rank, "UUID": run["actual_UUID"], "strict_counts": strict["strict_region_counts"],
                      "peak_allocated_bytes": run["peak_allocated_bytes"], "peak_reserved_bytes": run["peak_reserved_bytes"]})
    require(0 < child["whole_child_wall_seconds"] <= 270 and summary["controller_seconds"] <= 285
            and summary["peak_tree_RSS_bytes"] <= 180 * 2**30
            and all(summary["peak_board_increment_MiB"][str(i)] <= plan["budget"]["GPU_memory_MiB"][str(i)] for i in range(6)), "Actual total host/board/wall limits")
    artifact_bytes = sum(path.stat().st_size for path in (job / "worker").rglob("*") if path.is_file())
    require(artifact_bytes <= 2**30, "Actual1GiB total retained artifacts; stat only")
    return {"passed": True, "per_rank": ranks, "artifact_bytes_stat_only": artifact_bytes,
            "source_archive_scalar_and_producer_contract_reused": review["runtime_source_archive_integrity_closure"],
            "fresh_independent_state_tensor_finite_values": None}


def close(review, meta):
    prep, plan, manifest = meta.pinned(review["GPU_PREP"]), meta.pinned(review["GPU_AP"]), meta.pinned(review["GPU_MF"])
    require(plan["default_off"] is False and plan["dispatch_allowed"] is True and plan["endpoint_updates"] == {"candidate": 1}
            and all(plan[k] == v for k, v in prep.items() if k not in ("default_off", "dispatch_allowed", "source_sha256", "hold_reason"))
            and manifest["source_sha256"] == {**plan["source_sha256"], review["GPU_AP"]["path"]: review["GPU_AP"]["sha256"]}, "Protected actual inventory preparation/AP/MF")
    job = ROOT / "benchmarks/results/training_perf/gpu_queue/jobs" / plan["job_label"]
    require(job.name == manifest["label"] and job.is_relative_to(ROOT), "Exact inventory job identity")
    ledger = meta.pinned(review["shape_ledger"])
    require(all(ledger["checkpoint_identity"][key] == plan["checkpoint_identity"][key]
                for key in ("path", "stat", "bytes", "header_sha256", "full_sha256"))
            and len(ledger["layouts"]) == 410, "Retained original410 shape/checkpoint metadata")
    stems = {stem: value["layer"] for stem, value in ledger["layouts"].items()}
    try:
        runtime_result = runtime(review, meta, prep, plan, manifest, job)
    except (ValueError, KeyError, FileNotFoundError) as error:
        runtime_result = {"passed": False, "error": {"type": type(error).__name__, "message": str(error)},
                          "scope": "Missing/failed metadata is unknown; partial scalar evidence still analyzed"}
    ranks, vectors = [], []
    for rank in range(6):
        path = job / "worker/candidate" / f"layer-protocol-inventory-rank{rank}.json"
        try:
            record = meta.read(path, scalar=True)
            report, vector = chronology(record, rank, stems)
            report["evidence"] = meta.pins[str(path)]
            ranks.append(report); vectors.append(vector)
        except (ValueError, KeyError, FileNotFoundError, TypeError) as error:
            ranks.append({"rank": rank, "proposed_single_bucket_CPU_order_compatible": None,
                          "error": {"type": type(error).__name__, "message": str(error)}, "evidence": meta.pins.get(str(path))})
            vectors.append({})
        finally:
            record = None  # Never cache six parsed scalar event payloads.
    crossrank = {}
    for repetition, phase in PHASES:
        key = f"{repetition}:{phase}"; orders = [v.get(key) for v in vectors]
        available = [order for order in orders if order is not None]
        prefix = []
        if available:
            for elements in zip(*available):
                if len(set(elements)) != 1: break
                prefix.append(elements[0])
        crossrank[key] = {"ranks_available": len(available), "common_prefix_layers": prefix[:128],
                          "all6_collapsed_frontiers_identical": len(available) == 6 and all(v == available[0] for v in available),
                          "GPU_simultaneous_progress_known": False}
    compatible = [r["proposed_single_bucket_CPU_order_compatible"] for r in ranks]
    readiness = runtime_result["passed"] and all(v is True for v in compatible) and all(v["all6_collapsed_frontiers_identical"] for v in crossrank.values())
    return {"status": "OBSERVED_CPU_LAYER_ORDER_COMPATIBLE_NEXT_BINDING_ONLY" if readiness else "ACTUAL_LAYER_LIFECYCLE_BINDING_HELD",
            "runtime": runtime_result, "per_rank": ranks, "crossrank": crossrank,
            "prepare_binding_for_observed_first_update_only": readiness,
            "actual_one_bucket_incompatibility_observed": any(v is False for v in compatible),
            "limitations": ["CPU dispatch order does not prove CUDA completion, native internal stream use or collective deadlock safety.",
                "One warmup/Adam1 observation does not establish later batches or sustained training.",
                "Private VJP counts are measured, never assumed to be410 when inputs do not require gradients.",
                "Prepared callback chronology is unknown when native retains the original bound-method alias; layer/raw/VJP use is observed.",
                "Observer timing is diagnostic; no performance, bandwidth or quality promotion.",
                "Source/archive/scalar and producer finite-state contracts are reused; fresh state tensor values remain unknown."]}


def self_check():
    stems = {f"s{i}": i for i in range(60)}
    def fixture():
        events = [[0, "install", "ready", None, None, None, None, 0, None]]
        def add(kind, rep, phase, layer=None, stem=None, depth=0, error=None):
            events.append([len(events), kind, phase, rep, 0, layer, stem, depth, error])
        for rep, phase in PHASES:
            add("phase", rep, phase)
            for layer in (range(60) if phase == "forward" else range(59, -1, -1)):
                add("layer_begin", rep, phase, layer)
                add("raw_begin", rep, phase, layer, f"s{layer}", 1)
                add("raw_end", rep, phase, layer, f"s{layer}", 1)
                add("layer_end", rep, phase, layer, error="_StopRecomputationError" if phase == "backward" else None)
                if phase == "backward":
                    add("VJP_begin", rep, phase, layer, f"s{layer}")
                    add("VJP_end", rep, phase, layer, f"s{layer}")
        return {"schema": "sft31_scalar_layer_protocol_inventory_v2", "rank": 0, "events": events,
            "event_fields": FIELDS, "completed_training_export": True, "owned_methods_and_private_class_restored": True,
            "event_cap": 50000, "event_cap_reached": False, "live_frames_at_cleanup": [], "ownership_errors": [],
            "cleanup_errors": [], "new_tensor_reads_or_copies": 0, "new_GPU_synchronizations": 0, "module_full_backward_hooks_installed": 0}
    record = fixture(); report, _ = chronology(record, 0, stems)
    require(report["proposed_single_bucket_CPU_order_compatible"] is True, "Complete compatible synthetic order")
    record["completed_training_export"] = False
    require(chronology(record, 0, stems)[0]["proposed_single_bucket_CPU_order_compatible"] is None, "Partial cannot qualify")
    record = fixture(); events = record["events"]
    # A later access to layer0 after its layer1 interval is a genuine frontier contradiction.
    index = next(i for i, e in enumerate(events) if e[1] == "layer_end" and e[2] == "forward" and e[5] == 1)
    events[index + 1:index + 1] = [[0, "raw_begin", "forward", 0, 0, 0, "s0", 0, None], [0, "raw_end", "forward", 0, 0, 0, "s0", 0, None]]
    for seq, row in enumerate(events): row[0] = seq
    require(chronology(record, 0, stems)[0]["proposed_single_bucket_CPU_order_compatible"] is False, "Return to already passed layer rejected")
    record = fixture(); record["events"][2][7] = 1
    try: chronology(record, 0, stems)
    except ValueError: pass
    else: raise AssertionError("Malformed nesting accepted")
    require("torch" not in sys.modules, "Framework-free self-check")
    return {"passed": True, "cases": ["complete compatible frontiers", "partial remains unknown", "return to evicted layer incompatible", "malformed nesting rejected"],
            "synthetic_only": True, "actual_training_updates": 0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true"); parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--root-review", type=Path); parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.run and not args.self_check:
        print('{"default_off":true,"framework_imports":0,"tensor_payload_bytes":0,"raw_trace_bytes":0,"GPU_calls":0}'); return
    require(os.sched_getaffinity(0) == {45} and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
            and all(os.environ.get(k) == "1" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")), "CPU45/math1/empty CUDA")
    resource.setrlimit(resource.RLIMIT_AS, (COST["RAM_bytes"], COST["RAM_bytes"]))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("Declared120s scalar metadata reader")))
    signal.alarm(COST["wall_seconds"]); started = time.perf_counter()
    try:
        if args.self_check:
            result = self_check()
            hwm = int(next(x for x in Path("/proc/self/status").read_text().splitlines() if x.startswith("VmHWM:")).split()[1]) * 1024
            result.update(CPU_seconds=time.perf_counter() - started, peak_RSS_bytes=hwm, framework_imports=0, GPU_calls=0)
            print(json.dumps(result)); return
        require(args.root_review and args.output and not args.output.exists(), "Actual root binding and append-only output")
        meta = Metadata(); review = meta.read(args.root_review)
        meta.read(__file__, review["reader"])
        require(review["source_review_passed"] is True and review["cost"] == COST, "Explicit reader source/cost review")
        try: result = close(review, meta)
        except (ValueError, KeyError, FileNotFoundError, TypeError) as error:
            result = {"status": "ACTUAL_LAYER_LIFECYCLE_BINDING_HELD", "prepare_binding_for_observed_first_update_only": False,
                      "error": {"type": type(error).__name__, "message": str(error)}, "missing_evidence_remains_unknown": True}
        result.update(schema="sft31_actual_scalar_layer_lifecycle_reader_v1", refresh_utc=datetime.now(timezone.utc).isoformat(),
            qualification=QUALIFICATION, actual_metadata=meta.pins, logical_source_metadata_bytes_read=meta.bytes,
            tensor_payload_bytes_read=0, raw_trace_bytes_read=0, framework_imports=0, GPU_calls=0, CPU_seconds=time.perf_counter() - started)
        require(not any(k in sys.modules for k in ("torch", "numpy", "safetensors", "transformers")), "No framework imports")
        encoded = json.dumps(result, indent=2) + "\n"
        require(len(encoded.encode()) <= COST["report_bytes"], "Bounded compact report")
        with args.output.open("x") as stream: stream.write(encoded)
        print(json.dumps({"status": result["status"], "output": str(args.output), "CPU_seconds": result["CPU_seconds"]}))
    finally: signal.alarm(0)


if __name__ == "__main__": main()
