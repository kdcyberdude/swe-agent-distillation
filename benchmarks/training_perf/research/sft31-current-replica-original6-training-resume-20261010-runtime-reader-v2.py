"""Default-off CPU closure: one fresh terminal/state pass, no framework imports."""
import argparse
from array import array
import ast
from datetime import datetime, timezone
import hashlib
import json
import math
import os
import pathlib
from pathlib import Path
import resource
import signal
import struct
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = "sft31-current-replica-original6-training-resume-20261010-"
PREP = HERE / (PREFIX + "runtime-reader-preparation-v2.json")
FORMATS = {"BF16": ("H", 2, 0x7F80), "F32": ("I", 4, 0x7F800000), "F64": ("Q", 8, 0x7FF0000000000000)}
TORCH_DTYPES = {"torch.bfloat16": "BF16", "torch.float32": "F32", "torch.float64": "F64"}
QUALIFICATION = dict.fromkeys(("numerical", "pilot", "performance", "broader_quality", "time_to_equivalent_quality", "hardware_limit"), False)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def stat_tuple(path):
    s = Path(path).stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns]


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "Duplicate JSON/header key")
        result[key] = value
    return result


def decode(data):
    return json.loads(data, object_pairs_hook=unique_object)


class Budget:
    def __init__(self, source=128 * 2**20, payload=2**30 - 1):
        self.source_cap, self.payload_cap = source, payload
        self.source_bytes = self.payload_bytes = 0

    def count(self, count, payload=False):
        if payload:
            self.payload_bytes += count
            require(self.payload_bytes <= self.payload_cap, "Logical terminal/state payload bound")
        else:
            self.source_bytes += count
            require(self.source_bytes <= self.source_cap, "Logical source/metadata bound")


def pin_json(path, budget):
    path = Path(path)
    require(path.suffix == ".json" and path.stat().st_size <= 4 * 2**20, "Bounded JSON only")
    before = stat_tuple(path)
    data = path.read_bytes()
    budget.count(len(data))
    require(before == stat_tuple(path), "Metadata changed during read")
    return decode(data), {"path": str(path), "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def full_source_sha(path, budget):
    before = stat_tuple(path)
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            budget.count(len(block))
            digest.update(block)
    require(before == stat_tuple(path), "Frozen source changed during hash")
    return digest.hexdigest()


def stream_file(path, budget, join_hashes=None):
    """Strict contiguous safetensors and raw IEEE exponent checks; no conversion."""
    path = Path(path)
    before = stat_tuple(path)
    require(before[2] <= budget.payload_cap - budget.payload_bytes, "Declared whole-file payload fits")
    whole, metrics = hashlib.sha256(), {}
    with path.open("rb") as stream:
        prefix = stream.read(8)
        require(len(prefix) == 8, "Complete safetensors length prefix")
        size = struct.unpack("<Q", prefix)[0]
        require(2 <= size <= 2**20 and 8 + size <= before[2], "Bounded complete header")
        raw = stream.read(size)
        require(len(raw) == size, "Complete safetensors header")
        budget.count(8 + size, True)
        whole.update(prefix + raw)
        header = decode(raw)
        metadata = header.pop("__metadata__", None)
        require(metadata is None or isinstance(metadata, dict) and all(isinstance(k, str) and isinstance(v, str) for k, v in metadata.items()), "Safetensors string metadata")
        ranges = []
        for name, item in header.items():
            require(isinstance(name, str) and set(item) == {"dtype", "shape", "data_offsets"} and item["dtype"] in FORMATS, "Exact supported float tensor header")
            require(isinstance(item["shape"], list) and all(type(n) is int and n >= 0 for n in item["shape"]), "Integer tensor geometry")
            offsets = item["data_offsets"]
            require(isinstance(offsets, list) and len(offsets) == 2 and all(type(n) is int for n in offsets), "Integer extents")
            elements = math.prod(item["shape"])
            require(0 <= offsets[0] <= offsets[1] and offsets[1] - offsets[0] == elements * FORMATS[item["dtype"]][1], "Complete geometry/byte extent")
            ranges.append((offsets[0], offsets[1], name, elements))
        cursor = 0
        for start, end, name, elements in sorted(ranges):
            require(start == cursor, "Contiguous complete tensor extents; no gap/overlap")
            item = header[name]
            code, width, mask = FORMATS[item["dtype"]]
            require(array(code).itemsize == width, "IEEE integer word width")
            represented, remaining, nonfinite, scalar = hashlib.sha256(), end - start, 0, b""
            while remaining:
                block = stream.read(min(2**20, remaining))
                require(block and len(block) % width == 0, "Complete aligned represented tensor bytes")
                budget.count(len(block), True)
                remaining -= len(block)
                whole.update(block)
                represented.update(block)
                if join_hashes is not None and name in join_hashes:
                    join_hashes[name].update(block)
                words = array(code)
                words.frombytes(block)
                if sys.byteorder != "little":
                    words.byteswap()
                nonfinite += sum((value & mask) == mask for value in words)
                if elements == 1 and width in (4, 8):
                    scalar += block
            require(nonfinite == 0, "Nonfinite represented values: " + name)
            result = {"shape": item["shape"], "dtype": item["dtype"], "finite": True,
                "represented_sha256": represented.hexdigest(), "elements": elements,
                "data_offsets": [start, end], "nonfinite_count": nonfinite}
            if elements == 1 and scalar:
                result["scalar"] = struct.unpack("<f" if width == 4 else "<d", scalar)[0]
            metrics[name] = result
            cursor = end
        require(8 + size + cursor == before[2], "Every payload byte covered; no trailing bytes")
    require(before == stat_tuple(path), "Payload identity stable during fresh pass")
    return {"terminal": {"path": str(path), "bytes": before[2], "sha256": whole.hexdigest(),
                "header_sha256": hashlib.sha256(raw).hexdigest()}, "stat": before,
        "tensor_count": len(metrics), "tensors": metrics, "single_full_file_pass": True,
        "logical_terminal_bytes": before[2], "GPU_calls": 0, "training_updates": 0, "fresh_NLL": None}


def validate_state(record, metadata, names, geometry, rank):
    require(metadata["format"] == "sft_local_adapter_adam_state_v1" and metadata["rank"] == rank
            and metadata["world_size"] == 6 and metadata["parameter_names"] == names
            and len(names) == len(set(names)) == 220 and metadata["full_adapter_file"] == "adapters.full.safetensors", "Actual complete state identity")
    expected = {key for i in range(220) for key in (f"parameter_{i}", f"optimizer_{i}_exp_avg", f"optimizer_{i}_exp_avg_sq", f"optimizer_{i}_step")}
    require(set(record["tensors"]) == set(metadata["tensors"]) == expected, "Complete 220 adapter plus660 Adam tensor extents")
    for i, name in enumerate(names):
        parameter = metadata["tensors"][f"parameter_{i}"]
        require(parameter["parameter_name"] == name and parameter["global_shape"] == geometry[name]
                and parameter["distributed"] and parameter["mesh_ranks"] == list(range(6))
                and parameter["mesh_coordinate"] == [rank] and parameter["placements"] == ["S(0)"], "Original six-rank adapter shard geometry")
        for key in (f"parameter_{i}", f"optimizer_{i}_exp_avg", f"optimizer_{i}_exp_avg_sq", f"optimizer_{i}_step"):
            actual, declared = record["tensors"][key], metadata["tensors"][key]
            require(actual["shape"] == declared["local_shape"] and actual["dtype"] == TORCH_DTYPES[declared["dtype"]]
                    and actual["finite"] and declared["parameter_name"] == name, "Fresh represented state/metadata dtype and geometry")
            if key.endswith("_step"):
                require(declared["optimizer_key"] == "step" and actual["shape"] == [] and actual["scalar"] == 6, "All220 actual Adam step6 scalars")
            elif key.startswith("optimizer"):
                require(actual["shape"] == parameter["local_shape"] and declared["global_shape"] == parameter["global_shape"]
                        and declared["optimizer_key"] == key.split("_", 2)[2], "Actual per-parameter Adam moments")


def retained_function(path, name, bindings):
    source = Path(path).read_text()
    tree = ast.parse(source)
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    namespace = dict(bindings)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path) + ":unchanged_retained_contract", "exec"), namespace)
    return namespace[name]


def close(prep, budget=None):
    began, evidence, cache = time.monotonic(), {}, {}
    budget = budget if budget is not None else Budget()
    def get(path):
        path = str(path)
        if path not in cache:
            cache[path], evidence[path] = pin_json(path, budget)
            require(evidence[path] == prep["actual_metadata"][path], "Actual completed metadata pin")
        return cache[path]
    job, active = Path(prep["job"]), Path(prep["job"]) / "worker/candidate"
    ap, mf = prep["GPU_AP"]["path"], prep["GPU_MF"]["path"]
    plan, manifest, outer, receipt, summary, inner, child, config, result = [get(path) for path in (
        ap, mf, job / "launch.json", job / "receipt.json", job / "worker/result.json", active / "launch.json", active / "receipt.json", active / "config.json", active / "result.json")]
    gates = dict.fromkeys(prep["required_closure_gates"], False)
    require(receipt["exit_code"] == 0 and not receipt["timed_out"] and receipt["reason"] == "completed" and not receipt.get("resource_violation"), "Actual C0 outer prerequisite")
    require(manifest == get(job / "job.json") and manifest["source_sha256"] == outer["source_sha256"] == {**plan["source_sha256"], ap: prep["GPU_AP"]["sha256"]}, "Exact actual AP/MF/launch303 source closure")
    require(len(manifest["source_sha256"]) == prep["expected_source_count"] and plan["endpoint_updates"] == {"candidate": 6}, "Frozen candidate-only source count")
    archive_bytes = 0
    for path, digest in manifest["source_sha256"].items():
        require(Path(path).is_relative_to(ROOT) and full_source_sha(path, budget) == digest, "Fresh current pinned source: " + path)
        archive = job / "sources" / digest
        require(full_source_sha(archive, budget) == digest, "Fresh queue archive source: " + path)
        archive_bytes += archive.stat().st_size
    require(plan["job_label"] == manifest["label"] == receipt["label"] == job.name and manifest["kind"] == "diagnostic"
            and manifest["diagnostic_timing"] is True and plan["default_off"] is False and plan["dispatch_allowed"] is True, "Actual original6 diagnostic admission")
    require(stat_tuple(plan["checkpoint_identity"]["path"]) == plan["checkpoint_identity"]["stat"]
            and result["checkpoint_header_sha256"] == plan["checkpoint_identity"]["header_sha256"]
            and result["checkpoint_bytes"] == plan["checkpoint_identity"]["bytes"], "Original checkpoint stat and recorded represented header identity; no model payload read")
    gates["actual_source_AP_MF_archives"] = True
    command = [part.replace("{output}", str(job / "worker")) for part in manifest["command"]]
    child_command = [part.replace("{child_output}", str(active)) for part in plan["held_commands"]["child"]]
    require(outer["command"] == receipt["command"] == command and inner["command"] == child["command"] == child_command
            and inner["controller_pid"] == outer["pid"] and outer["job_sha256"] == prep["GPU_MF"]["sha256"]
            and config["outer_job"] == str(job) and config["outer_plan_sha256"] == inner["outer_plan_sha256"] == child["plan_SHA256"] == prep["GPU_AP"]["sha256"]
            and manifest["gpus"] == outer["gpus"] == receipt["gpus"] == list(range(6))
            and result["uuids"] == inner["uuids"] == outer["uuids"] == plan["GPU_UUIDs"], "Actual allsix controller/child argv and allocation")
    validate_witness = retained_function(prep["retained_witness_provider"], "validate_witness", {**globals(), "JOB": job, "MF_SHA": prep["GPU_MF"]["sha256"]})
    prior = get(prep["actual_update1_closure"]["path"])
    reference = get(prep["current_default_result"]["path"])
    completed_trajectory = retained_function(prep["pilot_worker_provider"], "completed_trajectory", globals())
    completed_trajectory(result, reference, {"training_fixture": prep["training_fixture"]})
    require(result["full_adapter_export"] and result["profiled_repetition"] is None and not result["diagnostic_timing"]
            and "heldout_quality" not in result and result["measured_loop"]["updates"] == 6, "Actual observer-free six productive updates; loop diagnostic status separate")
    states, per_rank = [], []
    for rank in range(6):
        runtime, startup, boot, ready, grouped, raw, scope, state, rows = [get(active / name) for name in (
            f"packed-retention-rank{rank}.json", f"lease-startup-rank{rank}.json", f"rank{rank}.boot.json", f"raw-original6-ready-rank{rank}.json",
            f"raw-original6-grouped-binding-rank{rank}.json", f"raw-resident-route-rank{rank}.json", f"replica-original6-backward-rank{rank}.json",
            f"rank{rank}.training-state.json", f"rank{rank}.json")]
        actual = result["per_rank"][rank]
        require(runtime["rank"] == startup["rank"] == boot["rank"] == rank and runtime["completed"] and runtime["mode"] == "candidate"
                and runtime["endpoint_updates"] == startup["endpoint_updates"] == 6 and runtime["plan_sha256"] == startup["plan_sha256"] == prep["GPU_AP"]["sha256"]
                and runtime["entry_sha256"] == startup["entry_sha256"] == prep["entry"]["sha256"]
                and runtime["executed_SFT_source_sha256"] == prep["generated_training_source_sha256"]
                and runtime["source_sha256"] == plan["source_sha256"] and runtime["Torch_threads"] == 4
                and runtime["actual_UUID"].removeprefix("GPU-") == plan["GPU_UUIDs"][rank].removeprefix("GPU-"), "Actual rank source/math/UUID closure")
        require(runtime["queue_ancestor_lease_witness"] == startup["queue_ancestor_lease_witness"] and boot["token"] == config["token"], "Actual boot/lease witness join")
        validate_witness(runtime["queue_ancestor_lease_witness"], boot, inner, outer, plan, {p: r["sha256"] for p, r in evidence.items()})
        require(actual["initial_adapter_sha256"] == prior["per_rank"][rank]["commoninitial220_sha256"] and len(actual["parameter_names"]) == 220, "Actual F update1 same initial220")
        require(rows["rows"] == actual["rows"] and len(rows["rows"]) == 7 and all(math.isfinite(row[k]) for row in rows["rows"] for k in ("global_loss_contribution", "adapter_grad_norm"))
                and all(row["adapter_grad_norm"] > 0 and not row["profiled"] for row in rows["rows"])
                and all(row["nonzero_lora_a_gradient_count"] > 0 for row in rows["rows"][2:]), "Finite genuine later learner gradients on all original updates")
        require(scope["completed_original6_export"] and scope["all_owned_class_and_flags_restored"] and not scope["cleanup_errors"]
                and not scope["primary_failure_retained"] and not scope["observer_instrumentation"] and len(scope["strict_scopes"]) == 1, "Actual private scope cleanup")
        strict = scope["strict_scopes"][0]
        require(strict["strict_region_counts"] == {"warmup": 120, "productive": 720}
                and strict["regions_restored_before_CPU_accumulation"] == 840 and strict["complete_backward_calls"] == strict["False5_complete_backward_returns"] == 420
                and strict["registry_restored"] and strict["native_class_unchanged"] and strict["class_backward_restored"]
                and strict["flags_final"] == runtime["final_flags"] == [False] * 5 and runtime["original_native_methods_restored"]
                and strict["CUBLAS_WORKSPACE_CONFIG"] is None and strict["CUBLAS_environment_unchanged"]
                and not strict["cleanup_errors"] and strict["productive_step"]["initial_adapter_sha256"] == actual["initial_adapter_sha256"], "Actual120/720/840/420 counts and False5/native/private restore")
        native_cache, rawstats, groupstats = runtime["original_native_final_cache"], raw["stats"], grouped["stats"]
        require(native_cache["GPU_current_layer_bytes"] == native_cache["CPU_input_layout_bytes"] == native_cache["GPU_projection_entries"] == 0 and native_cache["GPU_peak_layer_bytes"] <= 306561024
                and raw["completed"] and rawstats["native_removed"] == rawstats["raw_misses"] == 410 and rawstats["FSDP_native_weights"] == 0
                and rawstats["trainable_parameter_objects"] == 220 and rawstats["head_alias"] and rawstats["full_raw_preload_completed"]
                and rawstats["final_raw_bytes_before_close"] == 16473784320 and rawstats["owned_raw_released"] and rawstats["methods_restored"]
                and grouped["completed"] and grouped["binding_sha256"] == plan["grouped_forward_reuse"]["binding"]["sha256"]
                and groupstats["MLP_methods_restored"] and groupstats["reuse"]["methods_restored"] and groupstats["reuse"]["retained_cache_empty_after_close"]
                and ready["raw_owner_bytes"] == 16473784320 and ready["grouped_MLP_bindings"] == 60, "Original raw410/220 and grouped/cache ownership cleanup")
        cap = (plan["budget"]["GPU_memory_MiB"][str(rank)] - 1024) * 2**20
        require(runtime["allocator_cap_bytes"] == cap and 0 < runtime["peak_allocated_bytes"] <= runtime["peak_reserved_bytes"] <= cap
                and runtime["peak_RSS_bytes"] <= 208 * 2**30, "Actual rank allocation bound")
        states.append(state)
        per_rank.append({"rank": rank, "commoninitial220_sha256": actual["initial_adapter_sha256"], "strict_counts": strict["strict_region_counts"],
            "restores": 840, "complete_backward_calls": 420, "later_nonzero_LoRA_A_counts": [row["nonzero_lora_a_gradient_count"] for row in actual["rows"][2:]],
            "optimizer_steps": [row["optimizer_step"] for row in actual["rows"]], "peak_allocator_bytes": runtime["peak_reserved_bytes"]})
    for name in ("all6_ancestor_leases_and_child_argv", "common_initial220", "original_batches_and_warmup_reset_genuine_Adam6",
                 "all_rank_replica_counts_False5_and_registry_cleanup", "later_nonzero_LoRA_A_gradients"):
        gates[name] = True
    require(child["exit_code"] == 0 and 0 < child["whole_child_wall_seconds"] <= 630 and 0 < receipt["wall_seconds"] <= 720
            and summary["controller_seconds"] <= 690 and summary["peak_tree_RSS_bytes"] <= 208 * 2**30
            and all(summary["peak_board_increment_MiB"][str(rank)] <= plan["budget"]["GPU_memory_MiB"][str(rank)] for rank in range(6)), "Actual bounded child/controller/RAM/boards")
    artifact_bytes = sum(p.stat().st_size for p in (job / "worker").rglob("*") if p.is_file())
    require(artifact_bytes <= 2 * 2**30, "Actual worker artifact bound")
    gates["memory_time_artifact_caps"] = True
    fresh = stream_file(active / "adapters.full.safetensors", budget)
    geometry = prep["terminal_geometry"]
    require(fresh["terminal"]["bytes"] == 87681600 and fresh["tensor_count"] == 220 and set(fresh["tensors"]) == set(geometry)
            and all(v["dtype"] == "BF16" and v["shape"] == geometry[k] for k, v in fresh["tensors"].items()), "Fresh full220 BF16 exact terminal")
    state_results = []
    joined = {name: hashlib.sha256() for name in geometry}
    for rank in range(6):
        names = result["per_rank"][rank]["parameter_names"]
        scanned = stream_file(active / f"rank{rank}.training-state.safetensors", budget,
                              {f"parameter_{i}": joined[name] for i, name in enumerate(names)})
        validate_state(scanned, states[rank], result["per_rank"][rank]["parameter_names"], geometry, rank)
        state_results.append({"rank": rank, **scanned})
        per_rank[rank]["fresh_Adamstep6_scalars"] = 220
    require(all(joined[name].hexdigest() == fresh["tensors"][name]["represented_sha256"] for name in geometry),
            "Fresh full terminal bytes equal ordered actual six local adapter shards")
    gates["terminal220_and_Adam880_step6_finite"] = True
    return {"schema": "root_actual_replica_original6_runtime_closure_v1", "status": "CLOSED_REPLICA32_RAW_ORIGINAL6_RUNTIME_AND_TERMINALS_FINITE_ALL_QUALIFICATION_HELD",
        "closed_UTC": datetime.now(timezone.utc).isoformat(), "closure_passed": True, "actual_CUDA_fixture_eligible": True,
        "gates": gates, "qualification": QUALIFICATION, "AP": evidence[ap], "MF": evidence[mf],
        "outer_receipt": evidence[str(job / "receipt.json")], "result": evidence[str(active / "result.json")],
        "per_rank": per_rank, "fresh_terminal": fresh, "fresh_rank_states": state_results,
        "actual_metadata": evidence, "current_and_archived_source_count": len(manifest["source_sha256"]), "archived_source_bytes": archive_bytes,
        "logical_source_metadata_bytes": budget.source_bytes, "logical_payload_bytes": budget.payload_bytes,
        "single_fresh_terminal_and_each_rank_state_pass": True, "terminal_matches_fresh_rank_shards": True, "worker_artifact_bytes": artifact_bytes,
        "measured_loop": result["measured_loop"], "whole_child_wall_seconds": child["whole_child_wall_seconds"],
        "complete_child_board_energy": child["complete_child_board_energy"], "CPU_seconds": time.monotonic() - began,
        "scope": "Runtime/finite integrity only. New FP64 references, numerical/pilot/controlled performance/broader quality and hardware limits remain held. Root derives terminal integrity from this same fresh pass after pinning closure."}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--root-review", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"framework_imports":0,"GPU_calls":0}')
        return
    require(args.root_review and args.output and not args.output.exists(), "Explicit review and append-only output")
    require(os.sched_getaffinity(0) == {47} and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
            and all(os.environ.get(k) == "1" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")), "Actual CPU47 one-thread root allocation")
    resource.setrlimit(resource.RLIMIT_AS, (512 * 2**20, 512 * 2**20))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("Declared120s closure")))
    signal.alarm(120)
    try:
        budget = Budget()
        prep, prep_pin = pin_json(PREP, budget)
        review, review_pin = pin_json(args.root_review, budget)
        require(prep["default_off"] and not prep["dispatch_allowed"] and review["source_review_passed"] is True
                and review["preparation"] == prep_pin and review["reader"] == {"path": str(Path(__file__).resolve()), "sha256": full_source_sha(__file__, budget)}
                and review["cost"] == prep["runtime_cost"], "Exact root reader source/preparation/cost review; no CPU AP/MF")
        for path, digest in prep["source_sha256"].items():
            require(full_source_sha(path, budget) == digest, "Frozen reader/provider source")
        result = close(prep, budget)
        result.update(preparation=prep_pin, root_review=review_pin, framework_imports=0, GPU_calls=0, training_updates=0)
        require(not any(k in sys.modules for k in ("torch", "numpy", "transformers", "safetensors", "vllm")), "Framework-free fresh pass")
        with args.output.open("x") as stream:
            json.dump(result, stream, indent=2)
            stream.write("\n")
        print(json.dumps({"status": result["status"], "CPU_seconds": result["CPU_seconds"], "output": str(args.output)}))
    finally:
        signal.alarm(0)


if __name__ == "__main__":
    main()
