"""Default-off metadata/header readout; never loads represented BF16 arrays."""
import argparse
import ast
import hashlib
import json
import math
import signal
import struct
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = "sft31-current-raw-q59-localization-resume-20261010-"
PREP = HERE / (PREFIX + "raw-fixture-readout-preparation-v1.json")
RAW_BYTES = 16473784320
QUALIFICATION = {k: False for k in ("numerical", "pilot", "broader_quality", "performance", "time_to_equivalent_quality", "hardware_limit")}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def header(path):
    with Path(path).open("rb") as stream:
        prefix = stream.read(8)
        require(len(prefix) == 8, "Complete safetensors length")
        size = int.from_bytes(prefix, "little")
        require(0 < size <= 2**20, "Bounded safetensors header")
        data = stream.read(size)
    require(len(data) == size, "Complete safetensors header")
    result = json.loads(data)
    result.pop("__metadata__", None)
    previous = 0
    for value in sorted(result.values(), key=lambda x: x["data_offsets"]):
        start, end = value["data_offsets"]
        require(start == previous and end >= start and 8 + size + end <= Path(path).stat().st_size, "Contiguous bounded tensor offsets")
        width = {"BF16": 2, "F32": 4}.get(value["dtype"])
        require(width and end - start == math.prod(value["shape"]) * width, "Represented dtype/shape byte count")
        previous = end
    require(8 + size + previous == Path(path).stat().st_size, "No unrepresented payload suffix")
    return result, 8 + size, digest(data)


def verify_steps(path, entries, base):
    count = 0
    with Path(path).open("rb") as stream:
        for key, entry in entries.items():
            if key.endswith("_step"):
                require(entry["dtype"] == "F32" and entry["shape"] == [] and entry["data_offsets"][1] - entry["data_offsets"][0] == 4, "Original F32 Adam step scalar")
                stream.seek(base + entry["data_offsets"][0])
                value = struct.unpack("<f", stream.read(4))[0]
                require(math.isfinite(value) and value == 1, "Actual finite Adam step1")
                count += 1
    require(count == 220, "Complete220 Adam step scalars")
    return count


def fixture_contract(meta, native, entries):
    require(meta["rank"] == 3 and meta["mode"] == "candidate" and meta["completed"] and meta["observers_restored"], "Actual raw rank3 observer completion")
    require(meta["step"] == native["step"], "Same original update1/batch0/417/initialadapter witness")
    require(set(meta["records"]) == set(native["records"]) and len(meta["records"]) == 4, "Four q59/q58 original chunks")
    expected = {}
    comparisons = {}
    for key, record in meta["records"].items():
        original = native["records"][key]
        require(all(record[x] == original[x] for x in ("name", "part", "row_range", "spec")), "Identical original chunk/spec/checkpoint identity")
        require(record["backward_completed"] and record["B_zero"] and record["LoRA_scaling"] == 2, "Original completed backward/zeroB/scaling2")
        require(set(record["tensors"]) == set(original["tensors"]), "Same observed tensors")
        comparisons[key] = {}
        for name, tensor in record["tensors"].items():
            prior = original["tensors"][name]
            require(tensor["dtype"] == prior["dtype"] == "torch.bfloat16" and tensor["shape"] == prior["shape"] and tensor["device"] == "cuda:3", "Same represented BF16 geometry/device")
            require(len(tensor["stride"]) == len(tensor["shape"]) and all(x >= 0 for x in tensor["stride"]) and tensor["storage_offset"] >= 0 and len(tensor["represented_sha256"]) == 64, "Captured original layout and represented witness")
            expected[key + "|" + name] = tensor["shape"]
            comparisons[key][name] = {"represented_sha256_equal": tensor["represented_sha256"] == prior["represented_sha256"], "original_layout_equal": all(tensor[x] == prior[x] for x in ("shape", "stride", "storage_offset")), "scope": "Hash diagnostic only; finite values remain producer declarations"}
    require(set(entries) == set(expected) and all(entries[k]["dtype"] == "BF16" and entries[k]["shape"] == shape for k, shape in expected.items()), "Actual28 observed tensor headers")
    require(meta["represented_value_bytes"] == sum(math.prod(x) * 2 for x in expected.values()) == 498404480, "Fixed represented fixture bytes")
    require(all(x["whole_backward_inverse"] and not x["extra_decode_or_saved_tensor_unpack"] and x["original_matmul_and_validation_unchanged"] for x in meta["source_inverses"]), "Observation-only original raw backward inverse")
    return comparisons


def analyze(plan):
    prep = json.loads(PREP.read_text())
    require(plan["root_authorized"] is True and all(plan[k] == v for k, v in prep.items() if k != "default_off"), "Root admitted protected CPU readout")
    require(plan["default_off"] is False, "Default-off CPU readout")
    pins = plan["actual_metadata"]
    cache = {}
    byte_count = 0
    def get(path):
        nonlocal byte_count
        path = str(path)
        if path not in cache:
            data = Path(path).read_bytes()
            require(len(data) <= 8 * 2**20 and path in pins and digest(data) == pins[path], "Pinned bounded metadata: " + path)
            byte_count += len(data)
            require(byte_count <= 64 * 2**20, "64MiB logical metadata cap")
            cache[path] = json.loads(data)
        return cache[path]
    job = Path(prep["job_path"])
    closed = get(job / "receipt.json")
    if closed.get("exit_code") != 0 or closed.get("timed_out") or closed.get("reason") != "completed":
        return {"status": "UNQUALIFIED_CLOSED_RAW_COUNTERPART_FAILURE", "primary": closed, "actual_CUDA_fixture_eligible": False, "qualification": QUALIFICATION, "scope": "Failure retained; no retry, numerical cause unknown", "logical_metadata_bytes": byte_count}
    ap_path, mf_path = Path(plan["actual_AP"]), Path(plan["actual_MF"])
    ap, mf, outer = get(ap_path), get(mf_path), get(job / "launch.json")
    require(mf == get(job / "job.json") and pins[str(mf_path)] == pins[str(job / "job.json")] == outer["job_sha256"], "Exact actual MF/job/launch")
    require(mf["source_sha256"] == outer["source_sha256"] == {**ap["source_sha256"], str(ap_path): pins[str(ap_path)]}, "Exact AP+AP-only source closure")
    entry = ap["held_commands"]["controller"][1]
    require(entry == prep["raw_source"]["path"] and ap["source_sha256"][entry] == prep["raw_source"]["sha256"], "Exact current raw fixture source")
    command = [str(ROOT / "benchmarks/.venv/bin/python"), entry, "--run", "--plan", str(ap_path), "--output", str(job / "worker")]
    require(outer["command"] == closed["command"] == command and mf["command"] == command[:-1] + ["{output}"], "Concrete actual controller command/output")
    require(mf["label"] == closed["label"] == ap["job_label"] == job.name and mf["gpus"] == outer["gpus"] == closed["gpus"] == list(range(6)) and outer["uuids"] == ap["GPU_UUIDs"] and 0 < closed["wall_seconds"] <= 240, "Closed fullsix original allocation/deadline")
    native_review = get(prep["native_closed_review"]["path"])
    require(native_review["status"] == "CLOSED_NATIVE_Q59_Q58_FIXTURE_ELIGIBLE" and all(native_review["gates"].values()), "Earned native fixture reused")
    native_ap = get(native_review["controller_AP"]["path"])
    require(ap["checkpoint_identity"] == native_ap["checkpoint_identity"], "Same original checkpoint/header contract")
    stat = Path(ap["checkpoint_identity"]["path"]).stat()
    require([stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns] == ap["checkpoint_identity"]["stat"], "Current immutable checkpoint stat; no weight payload read")
    native_meta = get(native_review["metadata"]["path"])
    native_arm = Path(native_review["metadata"]["path"]).parent.parent
    arm = job / "worker/candidate"
    inner, receipt, result, config = (get(arm / n) for n in ("launch.json", "receipt.json", "result.json", "config.json"))
    child_command = [str(ROOT / "benchmarks/.venv/bin/torchrun"), "--standalone", "--nproc-per-node=6", "--", entry, "--run", "--plan", str(ap_path), "--mode", "candidate", "--output", str(arm)]
    require(inner["command"] == receipt["command"] == child_command and inner["controller_pid"] == outer["pid"] and inner["outer_plan_sha256"] == receipt["plan_SHA256"] == pins[str(ap_path)] and receipt["exit_code"] == 0 and 0 < receipt["whole_child_wall_seconds"] <= 180, "Actual candidate-only complete child")
    require(config["mode"] == receipt["mode"] == "candidate" and config["outer_job"] == str(job) and config["outer_plan_sha256"] == pins[str(ap_path)] and result["trajectory"] and result["full_adapter_export"] and result["diagnostic_timing"] and result["profiled_repetition"] is None and result["world_size"] == 6, "Original exported diagnostic update1")
    require(result["measured_loop"]["updates"] == 1 and result["measured_loop"]["input_tokens"] == 9581 and result["measured_loop"]["target_tokens"] == 417, "Original useful work; timings diagnostic only")
    lease_source = Path(prep["lease_validator"]["path"]).read_text()
    require(digest(lease_source.encode()) == prep["lease_validator"]["sha256"], "Pinned existing ancestor lease validator")
    tree = ast.parse(lease_source)
    function = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == "validate_witness")
    scope = {"ROOT": ROOT, "JOB": job, "MF_SHA": pins[str(mf_path)], "pathlib": __import__("pathlib"), "require": require}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(prep["lease_validator"]["path"]), "exec"), scope)
    header_bytes = 0
    rank_summaries = []
    for rank in range(6):
        runtime, startup, boot, ready, group, cleanup, state, rows = (get(arm / n) for n in (f"packed-retention-rank{rank}.json", f"lease-startup-rank{rank}.json", f"rank{rank}.boot.json", f"raw-original6-ready-rank{rank}.json", f"raw-original6-grouped-binding-rank{rank}.json", f"q59-hook-cleanup-rank{rank}.json", f"rank{rank}.training-state.json", f"rank{rank}.json"))
        require(all(x["rank"] == rank for x in (runtime, startup, boot, ready, group, cleanup, state, rows)) and runtime["completed"] and runtime["mode"] == startup["mode"] == "candidate" and runtime["endpoint_updates"] == startup["endpoint_updates"] == 1, "Actual six complete candidate ranks")
        require(runtime["plan_sha256"] == startup["plan_sha256"] == pins[str(ap_path)] and runtime["entry_sha256"] == startup["entry_sha256"] == ap["source_sha256"][entry] and runtime["source_sha256"] == ap["source_sha256"] and runtime["executed_SFT_source_sha256"] == prep["generated_training_source_sha256"] and runtime["queue_ancestor_lease_witness"] == startup["queue_ancestor_lease_witness"] and boot["token"] == config["token"], "Historical exact runtime source/boot joins")
        scope["validate_witness"](runtime["queue_ancestor_lease_witness"], boot, inner, outer, ap, pins)
        cap = (ap["budget"]["GPU_memory_MiB"][str(rank)] - 1024) * 2**20
        require(runtime["allocator_cap_bytes"] == cap and 0 < runtime["peak_allocated_bytes"] <= runtime["peak_reserved_bytes"] <= cap and runtime["peak_RSS_bytes"] <= 208 * 2**30 and runtime["actual_UUID"].removeprefix("GPU-") == ap["GPU_UUIDs"][rank].removeprefix("GPU-") and runtime["Torch_threads"] == 4, "Original memory/UUID/thread caps")
        require(runtime["original_native_methods_restored"] and runtime["final_flags"] == [False] * 5 and not runtime["fresh_initial_and_final_NLL"], "Actual original math/flag cleanup; no new quality score")
        require(ready["phase"] == group["phase"] == "training" and ready["raw_owner_bytes"] == RAW_BYTES and ready["grouped_MLP_bindings"] == 60 and ready["warmup_and_measured_training_not_yet_executed"] and group["completed"] and group["original_percall_BF16_input_VJP"], "Actual raw/grouped lifetime")
        route = get(arm / f"raw-resident-route-rank{rank}.json")
        stats = route["stats"]
        require(route["completed"] and route["phase"] == "training" and stats["native_removed"] == stats["raw_misses"] == 410 and stats["FSDP_native_weights"] == 0 and stats["trainable_parameter_objects"] == 220 and stats["head_alias"] and stats["full_raw_preload_completed"] and stats["raw_cap_bytes"] == stats["raw_peak_bytes"] == stats["final_raw_bytes_before_close"] == RAW_BYTES and stats["owned_raw_released"] and stats["methods_restored"] and stats["init_state_names_preserved"] and stats["raw_identity_guard_calls"] > 0 and stats["remaining_sentinel_calls"] > 0, "Raw410 storage/version/checkpoint/sentinel cleanup")
        cache = runtime["original_native_final_cache"]
        reuse = group["stats"]["reuse"]
        require(cache["GPU_current_layer_bytes"] == cache["CPU_input_layout_bytes"] == cache["GPU_projection_entries"] == 0 and not cache["CPU_input_layout_cache_enabled"] and group["stats"]["MLP_methods_restored"] and reuse["methods_restored"] and reuse["retained_cache_empty_after_close"] and reuse["maximum_retained_sibling_bytes"] <= 44040192, "Raw/native/grouped caches released")
        require(cleanup["completed_original_update_export"] and cleanup["all_observers_restored"] and not cleanup["cleanup_errors"] and not cleanup["primary_failure_retained"], "Actual observer cleanup, not closed flag alone")
        actual = result["per_rank"][rank]
        require(actual["initial_adapter_sha256"] == native_review["per_rank"][rank]["commoninitial220_sha256"] and actual["parameter_names"] == state["parameter_names"] and len(state["parameter_names"]) == 220 and len(state["tensors"]) == 880, "Actual common initial220 digest/name coverage")
        native_state = get(native_arm / f"rank{rank}.training-state.json")
        require(state["parameter_names"] == native_state["parameter_names"] and state["tensors"] == native_state["tensors"], "Same logical local/global named state geometry; no final-byte equality gate")
        require(rows["rows"] == actual["rows"] and len(rows["rows"]) == 2 and all(row["repetition"] == index and row["warmup"] == (index == 0) and row["batch_index"] == 0 and row["batch_sha256"] == native_meta["step"]["batch_sha256"] and row["global_target_tokens"] == 417 and row["optimizer_step"] == 1 and row["nonzero_lora_a_gradient_count"] == 0 and math.isfinite(row["global_loss_contribution"]) for index, row in enumerate(rows["rows"])), "Original warmup/reset/update1/finite zeroA schedule")
        entries, base, header_sha = header(arm / f"rank{rank}.training-state.safetensors")
        require(set(entries) == set(state["tensors"]) and all(entries[k]["shape"] == v["local_shape"] and entries[k]["dtype"] == {"torch.bfloat16": "BF16", "torch.float32": "F32"}[v["dtype"]] for k, v in state["tensors"].items()), "Actual880 adapter/Adam headers")
        verify_steps(arm / f"rank{rank}.training-state.safetensors", entries, base)
        header_bytes += base + 880
        rank_summaries.append({"rank": rank, "initial220_sha256": actual["initial_adapter_sha256"], "Adamstep1_scalars": 220, "state_header_sha256": header_sha, "raw410_released": True, "observer_cleanup": True})
    meta = get(arm / "q59-localization/rank3.json")
    payload = Path(meta["payload"]["path"])
    require(payload == arm / "q59-localization/rank3.safetensors" and payload.stat().st_size == meta["payload"]["bytes"] <= 512 * 2**20, "Exact bounded original observer payload")
    entries, base, header_sha = header(payload)
    comparisons = fixture_contract(meta, native_meta, entries)
    require(sum(p.stat().st_size for p in job.rglob("*") if p.is_file()) <= 1536 * 2**20, "Complete1.5GiB retained queued job")
    return {"status": "CLOSED_RAW_Q59_Q58_COUNTERPART_FIXTURE_ELIGIBLE_COMPARISON_HELD", "actual_CUDA_fixture_eligible": True, "qualification": QUALIFICATION, "gates": {k: True for k in native_review["gates"]}, "per_rank": rank_summaries, "represented_hash_diagnostics": comparisons, "raw_metadata": {"path": str(arm / "q59-localization/rank3.json"), "sha256": pins[str(arm / "q59-localization/rank3.json")]}, "payload": meta["payload"], "payload_sha_scope": "Producer declaration only; full payload hash/values not read", "finite_scope": "Source-bound producer checks; no independent BF16 value recomputation", "header_sha256": header_sha, "header_and_Adam_scalar_bytes": header_bytes + base, "logical_metadata_bytes": byte_count, "comparison_proposal": prep["comparison_proposal"], "causality": prep["causality"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"framework_imports":0,"GPU_calls":0}')
        return
    require(args.plan and args.output, "Root admitted CPU readout plan/output")
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("30s metadata readout deadline")))
    signal.alarm(30)
    began = time.monotonic()
    try:
        result = analyze(json.loads(args.plan.read_text()))
    except BaseException as error:
        result = {"status": "UNQUALIFIED_RAW_COUNTERPART_READOUT_FAILURE", "primary": {"type": type(error).__name__, "message": str(error)}, "actual_CUDA_fixture_eligible": False, "qualification": QUALIFICATION}
    result["CPU_readout"] = {"seconds": time.monotonic() - began, "scope": "Stdlib metadata, headers and1320 F32 Adam scalars only; no BF16 arrays/framework/GPU"}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    signal.alarm(0)


if __name__ == "__main__":
    main()
