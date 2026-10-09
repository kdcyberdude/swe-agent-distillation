"""Default-off retained CPU diagnostics; no native-relative quality acceptance."""
import argparse, datetime, hashlib, json, math, os, pathlib, resource, signal, struct, sys, time

HERE = pathlib.Path(__file__).resolve().parent
PREFIX = "sft31-current-raw-resident-retained-numerics-resume-20261009-"
READOUT_SHA = "ad75b1c7a077f1183ffd857217a86d880bcaebdddc805e09c804fd5a1a101168"
ARMS = ("control", "candidate")
CHUNK_ELEMENTS = 262144
BANDS = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 64.0)

def require(value, reason):
    if not value: raise ValueError(reason)

def read(path):
    p = pathlib.Path(path); require(p.suffix == ".json" and p.stat().st_size <= 4 * 2**20, "Small JSON only")
    return json.loads(p.read_text())

def sha(path):
    digest = hashlib.sha256()
    with pathlib.Path(path).open("rb") as stream:
        for b in iter(lambda: stream.read(2**20), b""): digest.update(b)
    return digest.hexdigest()

def entry_contract(entry):
    require(entry["dtype"] in ("BF16", "F32") and all(type(x) is int and x >= 0 for x in entry["shape"]), "Represented BF16/F32 geometry")
    left, right = entry["data_offsets"]; width = 2 if entry["dtype"] == "BF16" else 4
    require(type(left) is type(right) is int and 0 <= left <= right and right - left == math.prod(entry["shape"]) * width, "Exact encoded tensor byte interval")
    return width, math.prod(entry["shape"])

def header(path):
    with pathlib.Path(path).open("rb") as stream:
        length = struct.unpack("<Q", stream.read(8))[0]; require(0 < length <= 4 * 2**20, "Bounded safetensors header")
        entries = json.loads(stream.read(length))
    entries.pop("__metadata__", None); base, end = length + 8, 0
    for value in sorted(entries.values(), key=lambda x: x["data_offsets"]):
        entry_contract(value); require(value["data_offsets"][0] == end, "Complete nonoverlapping tensor coverage"); end = value["data_offsets"][1]
    require(base + end == pathlib.Path(path).stat().st_size, "Exact complete safetensors payload extent")
    return entries, base

def scalar_ulp(value, dtype):
    mantissa, minimum = (7, -133) if dtype == "BF16" else (23, -149)
    exponent = max(math.frexp(abs(value))[1] - 1 - mantissa, minimum) if value else minimum
    return math.ldexp(1.0, exponent)

def empty_metrics():
    return {"elements": 0, "native_ss": 0.0, "candidate_ss": 0.0, "error_ss": 0.0, "dot": 0.0, "nonfinite": 0, "native_nonzero": 0, "candidate_nonzero": 0, "native_zero_candidate_nonzero": 0, "sign_reversals": 0, "negative_native": 0, "negative_candidate": 0, "step_not_six": 0, "max_abs_error": 0.0, "native_ULP_band_counts": [0] * 9, "largest_error_coordinates": []}

def compare(np, paths, entries, bases, *, rank, stage):
    require(entries[0]["shape"] == entries[1]["shape"] and entries[0]["dtype"] == entries[1]["dtype"], "Matching represented local/global geometry before numerical comparison")
    dtype = entries[0]["dtype"]; _, count = entry_contract(entries[0]); out = empty_metrics()
    out["elements"] = count
    if not count: return out
    maps = [np.memmap(path, mode="r", dtype="<u2" if dtype == "BF16" else "<f4", offset=base + entry["data_offsets"][0], shape=(count,)) for path, entry, base in zip(paths, entries, bases)]
    for start in range(0, count, CHUNK_ELEMENTS):
        stop = min(count, start + CHUNK_ELEMENTS)
        arrays = [((x[start:stop].astype("<u4") << 16).view("<f4") if dtype == "BF16" else x[start:stop]).astype("<f8") for x in maps]
        a, b = arrays; finite = np.isfinite(a) & np.isfinite(b)
        out["nonfinite"] += int(np.count_nonzero(~finite)); require(bool(finite.all()), f"Nonfinite {stage} rank{rank}")
        delta = b - a; absolute = np.abs(delta)
        for k, v in (("native_ss", a * a), ("candidate_ss", b * b), ("error_ss", delta * delta), ("dot", a * b)): out[k] += float(v.sum(dtype=np.float64))
        for k, condition in (("native_nonzero", a != 0), ("candidate_nonzero", b != 0), ("native_zero_candidate_nonzero", (a == 0) & (b != 0)), ("sign_reversals", (a * b) < 0), ("negative_native", a < 0), ("negative_candidate", b < 0)): out[k] += int(np.count_nonzero(condition))
        if stage == "terminal_Adam_step": out["step_not_six"] += int(np.count_nonzero((a != 6) | (b != 6)))
        mantissa, minimum = (7, -133) if dtype == "BF16" else (23, -149)
        _, exponents = np.frexp(np.abs(a)); exponents = np.where(a == 0, minimum, np.maximum(exponents - 1 - mantissa, minimum))
        unit = np.ldexp(np.ones_like(a), exponents); ratios = absolute / unit
        for index in range(9):
            lower = BANDS[index - 1] if index else None; upper = BANDS[index] if index < 8 else None
            mask = (ratios == 0) if index == 0 else ((ratios > lower) & (ratios <= upper) if upper is not None else ratios > lower)
            out["native_ULP_band_counts"][index] += int(np.count_nonzero(mask))
        out["max_abs_error"] = max(out["max_abs_error"], float(absolute.max()))
        positions = np.argpartition(absolute, -min(3, len(absolute)))[-min(3, len(absolute)):]
        for index in positions:
            if absolute[index]: out["largest_error_coordinates"].append({"rank": rank, "flat_index": start + int(index), "native": float(a[index]), "candidate": float(b[index]), "absolute_error": float(absolute[index]), "native_ULP_units": float(ratios[index])})
        out["largest_error_coordinates"] = sorted(out["largest_error_coordinates"], key=lambda x: x["absolute_error"], reverse=True)[:3]
    del maps
    return out

def structural(stage, name, metrics):
    require(metrics["nonfinite"] == 0, "Finite retained values required")
    if stage == "update1_post_FSDP_preclip_gradient" and name.endswith("lora_A.weight"):
        require(metrics["native_nonzero"] == metrics["candidate_nonzero"] == 0, "Update1 LoRA_A must be exactly zero from zero initial LoRA_B")
    if stage == "terminal_Adam_exp_avg_sq": require(metrics["negative_native"] == metrics["negative_candidate"] == 0, "Adam second moments must be nonnegative")
    if stage == "terminal_Adam_step": require(metrics["step_not_six"] == 0, "Actual complete six optimizer updates")

def merge(target, value):
    for key in target:
        if key == "largest_error_coordinates": target[key] = sorted(target[key] + value[key], key=lambda x: x["absolute_error"], reverse=True)[:3]
        elif key == "native_ULP_band_counts": target[key] = [a + b for a, b in zip(target[key], value[key])]
        elif key == "max_abs_error": target[key] = max(target[key], value[key])
        else: target[key] += value[key]

def summarize(value):
    n, reference, actual, error = value["elements"], math.sqrt(value["native_ss"]), math.sqrt(value["candidate_ss"]), math.sqrt(value["error_ss"])
    return {**{k: v for k, v in value.items() if k not in ("native_ss", "candidate_ss", "error_ss", "dot")}, "relative_L2": error / reference if reference else (0.0 if not error else None), "native_RMS": reference / math.sqrt(n) if n else None, "cosine": value["dot"] / (reference * actual) if reference and actual else None, "max_abs_error_over_native_RMS": value["max_abs_error"] * math.sqrt(n) / reference if reference else None, "within_one_native_precision_ULP_fraction": sum(value["native_ULP_band_counts"][:3]) / n if n else None}

def analyze(prep, root):
    receipt, launch = (read(prep[k]["path"]) for k in ("closed_CPU_receipt", "closed_CPU_launch"))
    require(all(sha(prep[k]["path"]) == prep[k]["sha256"] for k in ("closed_CPU_receipt", "closed_CPU_launch", "closed_CPU_admission")), "Actual direct closed CPU source/command pins")
    require(receipt["exit_code"] == 0 and not receipt["timed_out"] and receipt["result"] == prep["closed_readout"] and all(receipt[k] == v for k, v in launch.items()) and receipt["reader"]["sha256"] == "3abb16c149a6959de6c1d02ffb2cc0bbbb4442a527798b4a6ed0a07756cba181" and receipt["admission"] == prep["closed_CPU_admission"] and receipt["command"][-1] == prep["closed_readout"]["path"], "Actual direct successful framework-free CPU readout")
    readout = read(prep["closed_readout"]["path"])
    require(sha(prep["closed_readout"]["path"]) == READOUT_SHA == prep["closed_readout"]["sha256"] and readout["complete_cycle_result"] and readout["gradient_diagnostics"]["matching_actual_initial_adapter_bytes_proved"], "Same source-bound complete training/common initial adapter geometry and bytes")
    require(readout["original_protocol"]["input_tokens"] == 58910 and readout["original_protocol"]["target_tokens"] == 2365 and all(x["all_exported_Adam_steps"] == 6 and x["adapter_count"] == 220 for a in ARMS for x in readout["full_export_proofs"][a]), "Same masked batches and220/Adamstep6 protocol")
    import numpy as np
    require(root["actual_payloads"] and set(root["actual_payloads"]) == set(prep["payload_files"]) and sum(pathlib.Path(p).stat().st_size for p in root["actual_payloads"]) <= 2 * 2**30, "Exact26 retained files and2GiB total read cap")
    for path, digest in root["actual_payloads"].items(): require(sha(path) == digest, "Admitted retained bytes drift: " + path)
    worker = pathlib.Path(prep["worker"]); accumulated, tensor_pairs = {}, 0
    for rank in range(6):
        metadata_paths = [worker / a / f"rank{rank}.training-state.json" for a in ARMS]
        require(all(sha(metadata_paths[i]) == readout["full_export_proofs"][a][rank]["metadata_sha256"] for i, a in enumerate(ARMS)), "Prior complete named metadata digest join")
        metadata = [read(p) for p in metadata_paths]
        require(metadata[0]["parameter_names"] == metadata[1]["parameter_names"] and len(metadata[0]["parameter_names"]) == 220 and all(len(x["tensors"]) == 880 for x in metadata), "Complete same named local adapter/Adam coverage")
        for file_kind in ("gradients", "training-state"):
            paths = [worker / a / f"rank{rank}.{file_kind}.safetensors" for a in ARMS]
            headers, bases = zip(*(header(p) for p in paths)); require(set(headers[0]) == set(headers[1]), "Identical represented tensor coverage")
            expected = {f"parameter_{i}" for i in range(220)} if file_kind == "gradients" else set(metadata[0]["tensors"])
            require(set(headers[0]) == expected, "Complete220 gradient/880 adapter-Adam tensors")
            if file_kind == "training-state":
                require(all(root["actual_payloads"][str(paths[i])] == readout["full_export_proofs"][a][rank]["local_tensor_sha256"] for i, a in enumerate(ARMS)), "Previously verified220/880 export-byte join")
            for key in headers[0]:
                records = [x["tensors"][key] for x in metadata]
                require(all(records[0].get(k) == records[1].get(k) for k in ("parameter_name", "local_shape", "global_shape", "dtype", "distributed", "mesh_ranks", "mesh_coordinate", "placements", "optimizer_key")), "Comparable named local shard geometry")
                require(all(headers[i][key]["shape"] == records[i]["local_shape"] and {"BF16": "torch.bfloat16", "F32": "torch.float32"}[headers[i][key]["dtype"]] == records[i]["dtype"] for i in range(2)), "Header/native represented geometry and precision")
                name = records[0]["parameter_name"]
                stage = "update1_post_FSDP_preclip_gradient" if file_kind == "gradients" else ("terminal_adapter_local" if key.startswith("parameter_") else "terminal_Adam_" + records[0]["optimizer_key"])
                value = compare(np, paths, [x[key] for x in headers], bases, rank=rank, stage=stage)
                structural(stage, name, value); ident = stage + ":" + name
                merge(accumulated.setdefault(ident, empty_metrics()), value); tensor_pairs += 1
    paths = [worker / a / "adapters.full.safetensors" for a in ARMS]; headers, bases = zip(*(header(p) for p in paths))
    require(set(headers[0]) == set(headers[1]) == set(metadata[0]["parameter_names"]), "Complete220 named terminal full adapters")
    require(all(headers[a][name]["shape"] == metadata[a]["tensors"][f"parameter_{i}"]["global_shape"] for a in range(2) for i, name in enumerate(metadata[a]["parameter_names"])), "Named full adapter global geometry")
    for name in headers[0]:
        value = compare(np, paths, [x[name] for x in headers], bases, rank=-1, stage="terminal_adapter_full")
        structural("terminal_adapter_full", name, value); accumulated["terminal_adapter_full:" + name] = value; tensor_pairs += 1
    b_grads = [v for k, v in accumulated.items() if k.startswith("update1_post_FSDP_preclip_gradient:") and k.endswith("lora_B.weight")]
    require(sum(v["native_nonzero"] for v in b_grads) > 0 and sum(v["candidate_nonzero"] for v in b_grads) > 0, "Genuine nonzero update1 LoRA_B gradients in both arms")
    values = {k: summarize(v) for k, v in accumulated.items()}
    return {"status": "RETAINED_NATIVE_RELATIVE_GRADIENT_STATE_DIAGNOSTICS_FINITE_STRUCTURAL_GATES_PASS_QUALITY_HELD", "tensor_pairs_compared": tensor_pairs, "named_metrics": values, "largest_relative_L2_tensor_diagnostics": sorted([{"tensor": k, "relative_L2": v["relative_L2"]} for k, v in values.items() if v["relative_L2"] is not None], key=lambda x: x["relative_L2"], reverse=True)[:24], "distribution_bands_native_ULP_units": list(BANDS) + ["above64"], "structural_gates_passed": True, "scope": prep["policy"], "next_pilot": prep["next_pilot"], "new_model_or_high_precision_reference_contractions": 0, "CPU_FP64_vector_statistics": "Error/RMS/cosine accumulations only; no model/GEMM/reference computation", "independent_finite_array_screen": True}

def main():
    cli = argparse.ArgumentParser(); cli.add_argument("--run", action="store_true"); cli.add_argument("--plan"); cli.add_argument("--output"); args = cli.parse_args()
    if not args.run: print('{"default_off":true,"GPU_calls":0,"payload_reads":0}'); return
    started = time.monotonic(); signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("120-second retained CPU screen"))); signal.alarm(120)
    resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30)); resource.setrlimit(resource.RLIMIT_FSIZE, (4 * 2**20, 4 * 2**20))
    require(sorted(os.sched_getaffinity(0)) == [46] and not os.environ.get("CUDA_VISIBLE_DEVICES") and all(os.environ.get(k) == "1" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")), "CPU46/math1/no GPU")
    root = read(args.plan); require(root.get("root_admitted") is True and root.get("actual_array_reads_admitted") is True and root.get("controlled_GPU_comparison_closed_or_quiet_gap") is True, "Root array-cost and quiet-window admission required")
    require(sha(root["preparation"]["path"]) == root["preparation"]["sha256"], "Exact prospective policy/preparation")
    prep = read(root["preparation"]["path"]); require(prep["default_off"] and not prep["dispatch_allowed"] and root["reader_sha256"] == prep["reader"]["sha256"] == sha(__file__), "Pinned default-off implementation")
    for path, digest in prep["source_sha256"].items(): require(sha(path) == digest, "Source-policy drift")
    try: result = analyze(prep, root)
    except (ValueError, KeyError, FileNotFoundError, TimeoutError) as error: result = {"status": "UNQUALIFIED_RETAINED_NUMERICAL_SCREEN_FAILED_OR_UNKNOWN", "cause": str(error), "structural_gates_passed": False}
    require(not any(x in sys.modules for x in ("torch", "transformers", "vllm")), "No framework import")
    result.update({"schema": "raw_resident_retained_native_relative_screen_v1", "refresh_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "CPU_seconds": time.monotonic() - started, "preparation": root["preparation"], "closed_readout": prep["closed_readout"], "evidence_payload_SHA256": root["actual_payloads"], "framework_imports": 0, "GPU_calls": 0, "numerical_qualified": False, "implementation_repeatability_qualified": False, "fresh_pilot_training_quality_qualified": False, "broader_quality_qualified": False, "performance_qualified": False, "automatic_promotion": False, "first_unreduced_local_divergence": "unknown", "higher_precision_full_model_reference": "absent", "time_to_equivalent_quality": None})
    output = pathlib.Path(args.output); require(not output.exists(), "Append-only diagnostic output"); output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n"); signal.alarm(0)

if __name__ == "__main__": main()
