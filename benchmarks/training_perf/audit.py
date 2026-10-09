"""Verify tracker provenance, fixed batches and overall/per-GPU consistency."""
from datetime import datetime, timezone
from collections import defaultdict
import ast
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "benchmarks/results/training_perf"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_hashes(evidence):
    pairs = evidence.items() if isinstance(evidence, dict) else ((e["path"], e["sha256"]) for e in evidence)
    for path, digest in pairs:
        if sha(Path(path)) != digest:
            raise ValueError(f"Diagnostic evidence changed: {path}")


def check_qualification(records):
    groups = defaultdict(list)
    for record in records:
        directory = OUTPUT / record["label"]
        receipt = json.loads((directory / "receipt.json").read_text())
        source_path = directory / "code/sft.py"
        source = ast.parse(source_path.read_text()) if source_path.exists() else ast.Module(body=[], type_ignores=[])
        uses_varying = any(isinstance(node, ast.ImportFrom) and node.module == "varying_input" for node in ast.walk(source))
        names = ["sft.py", "fused_softmax.py", "window_attention.py", "window_vjp.cu", "window_softmax.cu", "selective_checkpointing.py"] + (["varying_input.py"] if uses_varying else [])
        hashes = {name: receipt.get("source_sha256", {}).get(name) for name in names}
        for name, digest in list(hashes.items()):
            archived = directory / "code" / name
            if not archived.exists():
                hashes[name] = None
            elif digest is not None and sha(archived) != digest:
                raise ValueError("Repeatability source snapshot changed")
        seed = 7 if any(isinstance(node, ast.Call) and ast.unparse(node.func) == "torch.manual_seed" and len(node.args) == 1 and isinstance(node.args[0], ast.Constant) and node.args[0].value == 7 for node in ast.walk(source)) else None
        key = json.dumps([record.get("cohort"), record.get("protocol"), receipt["uuids"], record.get("repeat_count", 12), record["configuration"], hashes, seed, record["label"] if any(value is None for value in hashes.values()) else None], sort_keys=True)
        groups[key].append(record)
        diagnostic, qualification = record["exact_diagnostic"], record["qualification"]
        comparison = record.get("comparison")
        if "native_reference_gate" in record:
            expected_diagnostic = "reference" if not comparison else "exact diagnostic" if record["native_reference_gate"] == "exact" else "exact diagnostic failed"
        else:
            expected_diagnostic = "reference" if not comparison else "exact diagnostic" if comparison["exact_loss_and_gradients"] else "tolerance diagnostic" if comparison["bf16_diagnostic_tolerance_pass"] else "exact diagnostic failed"
        expected_status = "reference" if diagnostic == "reference" else "numerically qualified" if diagnostic == "exact diagnostic" else "provisional"
        expected_accuracy = "reference" if diagnostic == "reference" else "native contract preserved" if diagnostic == "exact diagnostic" else "differences observed"
        if diagnostic != expected_diagnostic or record["status"] != expected_status or qualification["training_quality"] != {"status": "unmeasured"} or qualification["numerical_accuracy"] != {"status": expected_accuracy, "exact_diagnostic": diagnostic, "higher_precision_accuracy": "unmeasured"}:
            raise ValueError("Numerical regression, higher-precision accuracy or training quality were conflated")
        repeatability = qualification["repeatability"]
        if repeatability["seed"] != seed or repeatability["scope"] != "Same frozen input, protocol, GPU allocation and worker/kernel hashes; no cross-seed claim":
            raise ValueError("Repeatability seed or measurement scope changed")
    for group in groups.values():
        for record in group:
            repeatability = record["qualification"]["repeatability"]
            expected = [other["label"] for other in group if other is not record]
            if repeatability["matching_run_labels"] != expected or repeatability["status"] != ("repeated matching captures" if expected else "single capture"):
                raise ValueError("Repeatability claim does not match workload, GPUs, seed and actual dependency hashes")


def rounded_bf16_reference(reference):
    """Independent ties-even rounding from each FP64 value's exact ratio."""
    import torch
    bits = []
    for value in reference.flatten().tolist():
        sign = 32768 if math.copysign(1., value) < 0 else 0
        exponent = math.frexp(abs(value))[1] - 1 if value else -127
        numerator, denominator = abs(value).as_integer_ratio()
        shift = max(exponent - 7, -133)
        if shift < 0:
            numerator <<= -shift
        else:
            denominator <<= shift
        mantissa, remainder = divmod(numerator, denominator)
        mantissa += 2 * remainder > denominator or 2 * remainder == denominator and mantissa % 2 == 1
        bits.append(sign | (mantissa if exponent < -126 else (exponent + 127) * 128 + mantissa - 128))
    return torch.tensor(bits, dtype=torch.uint16).view(torch.bfloat16).reshape(reference.shape)


def check_contraction_accuracy_reports(paths):
    """Verify sampled represented-intermediate arithmetic, without a training claim."""
    import torch
    from safetensors.torch import load_file
    torch.set_num_threads(2)
    summaries = []
    for path in map(Path, paths):
        corrected = json.loads(path.read_text())
        directory = path.parent
        original = json.loads(Path(corrected["original_report"]["path"]).read_text())
        receipt = json.loads((directory / "receipt.json").read_text())
        sources = json.loads((directory / "correction-source-evidence.json").read_text())["sources"]
        retained_sources = {str(Path(entry["original_path"]).resolve()): entry for entry in sources}
        check_hashes({entry["retained_path"]: entry["sha256"] for entry in sources})
        for source in (*original["source"], corrected["corrected_metric_source"], corrected["reassessment_source"]):
            archived = directory / "code" / Path(source["path"]).name if source in original["source"] else Path(retained_sources[str(Path(source["path"]).resolve())]["retained_path"])
            if sha(archived) != source["sha256"]:
                raise ValueError("Sampled accuracy original or corrected source changed")
        plan_source = Path(retained_sources[str(Path(original["plan"]["path"]).resolve())]["retained_path"])
        plan = json.loads(plan_source.read_text())
        worker = ast.parse((directory / "code/contraction_accuracy_probe.py").read_text())
        assignments = {node.targets[0].id: node.lineno for node in ast.walk(worker) if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in ("plan", "case")}
        if assignments["plan"] >= assignments["case"]:
            raise ValueError("Sampled accuracy plan was not loaded before the real case and assessment")
        check_hashes(plan["evidence_sha256"])
        check_hashes({corrected["original_report"]["path"]: corrected["original_report"]["sha256"]})
        rows = plan["spot_rows"]
        coverage = {"rows": rows, "row_fraction": len(rows) / plan["tokens"], "full_sequence_assessed": False}
        if sha(plan_source) != original["plan"]["sha256"] or plan.get("created_utc", "") >= receipt["started_utc"] or receipt["exit_code"] or receipt["timed_out"] or receipt["physical_indices"] != [plan["execution_gpu"]] or receipt["uuids"] != [original["execution_uuid"]] or original["coverage"] != coverage or corrected["coverage"] != coverage or original["tokens"] != plan["tokens"] or original["worker_seconds"] > 120 or original["peak_nvml_used_bytes"] > 12 * 2**30:
            raise ValueError("Sampled accuracy preregistration, execution budget or coverage changed")
        if not original["captured_output_reference_check"]["raw_bytes_exact"]:
            raise ValueError("Sampled accuracy reconstructed native output differs from its stored capture")
        outcomes = {}
        for operation, report in corrected["operations"].items():
            previous = original["operations"][operation]
            check_hashes({report["proof"]["path"]: report["proof"]["sha256"]})
            proof = load_file(report["proof"]["path"])
            matrix, operand, reference, magnitude = [proof[key] for key in ("matrix16_selected", "operand16", "reference64", "sum_absolute_products64")]
            if reference.shape != (8, len(rows), 256) or not torch.isfinite(reference).all() or any(sha(Path(source["path"])) != source["sha256"] for source in previous["retained_sources"]):
                raise ValueError("Sampled accuracy finite geometry or retained tensor evidence changed")
            for key, value in (("matrix16_selected", matrix), ("operand16", operand)):
                if hashlib.sha256(value.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest() != previous["reference_operand_sha256"][key]:
                    raise ValueError("Sampled accuracy represented operands changed")
            cpu_reference = torch.bmm(matrix.double(), operand.double())
            cpu_magnitude = torch.bmm(matrix.double().abs(), operand.double().abs())
            gamma = matrix.shape[-1] * torch.finfo(torch.float64).eps / (1 - matrix.shape[-1] * torch.finfo(torch.float64).eps)
            if ((cpu_reference - reference).abs() > gamma * cpu_magnitude + torch.finfo(torch.float64).tiny).any() or not torch.equal(cpu_magnitude, magnitude):
                raise ValueError("Sampled GPU FP64 reference does not match the represented CPU dot products")
            floor = rounded_bf16_reference(reference)
            if report["exact_floor_differs_from_torch_direct_cast_count"] != int((floor.view(torch.int16) != reference.to(torch.bfloat16).view(torch.int16)).sum()):
                raise ValueError("Double-rounding correction count differs from exact-ratio BF16 rounding")
            spacing = torch.pow(2., torch.floor(torch.log2(floor.double().abs())).clamp_min(-126) - 7)
            rms = float(reference.square().mean().sqrt())
            outcomes[operation] = {}
            for name, value in (("native", proof["native16"]), ("halo64", proof["halo16"]), ("correctly_rounded_bf16_floor", floor)):
                metrics = report["metrics"][name]
                absolute = (value.double() - reference).abs()
                row_error = absolute.square().mean(-1).sqrt()
                element_violations = (absolute > 1.5 * spacing + 1e-6 * rms).nonzero()
                row_violations = (row_error > .0045 * reference.square().mean(-1).sqrt() + 1e-6 * rms).nonzero()
                passes = bool(torch.isfinite(value).all()) and not len(element_violations) and not len(row_violations)
                ordered = lambda tensor: torch.where(tensor.view(torch.int16) < 0, -(tensor.view(torch.int16).to(torch.int32) & 32767), tensor.view(torch.int16).to(torch.int32))
                steps = (ordered(value) - ordered(floor)).abs()
                if metrics["passes_prespecified_component_budget"] != passes or metrics["elements"] != reference.numel() or len(metrics["elementwise_violations"]) != len(element_violations) or metrics["row_violation_coordinates"] != [[h, rows[r]] for h, r in row_violations.tolist()] or not math.isclose(metrics["relative_rmse"], float(absolute.square().mean().sqrt() / rms), rel_tol=1e-12) or not math.isclose(metrics["absolute_error"]["max"], float(absolute.max()), rel_tol=1e-12) or metrics["steps_from_correct_rounding"]["max"] != int(steps.max()) or not math.isclose(metrics["error_in_bf16_ulp"]["max"], float((absolute / spacing).max()), rel_tol=1e-12):
                    raise ValueError("Sampled component outcome does not reproduce the predeclared numerical budgets")
                outcomes[operation][name] = passes
            for check in report["cpu_fsum_checks"]:
                head, row, dimension = check["index"]
                index = rows.index(row)
                accurate = math.fsum(x * y for x, y in zip(matrix[head, index].double().tolist(), operand[head, :, dimension].double().tolist()))
                rounding_agrees = bool(rounded_bf16_reference(torch.tensor(accurate, dtype=torch.float64)) == floor[head, index, dimension])
                if accurate != check["cpu_fsum"] or float(reference[head, index, dimension]) != check["gpu_fp64"] or check["bf16_rounding_agrees"] != rounding_agrees or not rounding_agrees:
                    raise ValueError("Sampled CPU fsum or direct ties-even reference check changed")
            for kind in ("native", "candidate"):
                value = proof["native16" if kind == "native" else "halo16"]
                if not torch.equal(value.view(torch.uint8), proof[f"retained_{kind}16"].view(torch.uint8)):
                    raise ValueError("Sampled component reference does not apply to the retained actual candidate")
        summaries.append({"run": directory.name, "coverage": coverage, "outcomes": outcomes, "training_quality": "unmeasured"})
    return summaries


def check_attention_diagnostic(diagnostic, data):
    if not diagnostic:
        return
    directory = OUTPUT / diagnostic["run"]
    report = json.loads((directory / "attention-bottleneck-analysis.json").read_text())
    if diagnostic["report"] != report:
        raise ValueError("Progress attention attribution differs from the source report")
    check_hashes(diagnostic["evidence"])
    check_hashes(report["evidence"])
    if diagnostic.get("next_target_note"):
        note = json.loads((directory / "attention-next-target.json").read_text())
        if diagnostic["next_target_note"] != note:
            raise ValueError("Attention next-target note differs from its retained evidence")
        check_hashes(note["evidence"])
    result = json.loads((directory / "result.json").read_text())
    receipt = json.loads((directory / "receipt.json").read_text())
    source = next(row for row in data["diagnostic_runs"] if row["label"] == diagnostic["run"])
    if diagnostic["cohort"] != source["cohort_sha256"] or not result["diagnostic_timing"]:
        raise ValueError("Attention diagnostic cohort or timing exclusion changed")
    if report["configuration"] != {key: result[key] for key in ("softmax", "checkpoint_cache", "assignment")}:
        raise ValueError("Attention diagnostic configuration differs from its worker")
    rank = receipt["physical_indices"].index(report["profiled_gpu"])
    events = json.loads((directory / f"rank{rank}.trace.json").read_text())["traceEvents"]
    operators = {e["args"]["External id"]: e["name"] for e in events
                 if e.get("cat") == "cpu_op" and "External id" in e.get("args", {})}
    bmm, rows = defaultdict(lambda: [0, 0.]), defaultdict(lambda: [0, 0.])
    kernels = [e for e in events if e.get("cat") == "kernel"]
    for event in kernels:
        name = event["name"]
        if operators.get(event.get("args", {}).get("External id")) == "aten::bmm":
            bmm[name][0] += 1
            bmm[name][1] += event["dur"] / 1e6
        if any(part in name for part in ("packed_forward(", "packed_vjp<", "fused_forward(", "fused_vjp<", "recompute_vjp(")):
            rows[name][0] += 1
            rows[name][1] += event["dur"] / 1e6
    for values, key, total in ((bmm, "bmm_kernels", "selected_attention_bmm_summed_seconds"),
                               (rows, "row_kernels", "softmax_row_summed_seconds")):
        actual = {row["kernel"]: [row["launches"], row["summed_seconds"]] for row in report[key]}
        if dict(values) != actual or not math.isclose(sum(v[1] for v in values.values()), report[total], rel_tol=1e-12):
            raise ValueError("Attention kernel attribution does not reproduce from the trace")
    from profile_summary import union
    elapsed = union([(e["ts"], e["ts"] + e["dur"]) for e in kernels]) / 1e6
    if not math.isclose(elapsed, report["all_kernel_union_seconds"], rel_tol=1e-12) or report["profiled_update"] != result["profiled_repetition"]:
        raise ValueError("Attention kernel union or measured update differs from the trace")


def check_memory_diagnostic(diagnostic, data):
    if not diagnostic:
        return
    import torch
    from safetensors.torch import load_file
    torch.set_num_threads(4)
    check_hashes(diagnostic["evidence"])
    before, after = [OUTPUT / diagnostic[key] for key in ("before_run", "run")]
    source = OUTPUT / diagnostic["source_sft_run"]
    case = source / "rank4-components/attention-cases/local.safetensors"
    metadata = case.with_suffix(".json")
    comparison = json.loads((after / "ncu-attention-byte-comparison.json").read_text())
    if diagnostic["comparison"] != comparison or Path(diagnostic["case_path"]) != case or Path(diagnostic["metadata_path"]) != metadata:
        raise ValueError("Progress memory diagnostic differs from its captured evidence")
    check_hashes(comparison["evidence_sha256"])
    source_record = next(row for row in data["diagnostic_runs"] if row["label"] == source.name)
    if diagnostic["cohort"] != source_record["cohort_sha256"] or diagnostic["profiled_gpu"] != 4:
        raise ValueError("Memory diagnostic cohort or GPU changed")
    source_receipt = json.loads((source / "receipt.json").read_text())
    source_result = json.loads((source / "result.json").read_text())
    gpu = source_receipt["uuids"][source_receipt["physical_indices"].index(4)]
    case_tensors = load_file(str(case))
    reports, totals = [], []
    metrics = ("dram__bytes_read.sum", "dram__bytes_write.sum", "dram__bytes.sum", "gpu__time_duration.sum")
    for directory, mode in ((before, diagnostic["before_implementation"]), (after, diagnostic["after_implementation"])):
        actual = json.loads((directory / "ncu-attention.json").read_text())
        counter = json.loads((directory / "ncu-attention-counters.json").read_text())
        launch = json.loads((directory / "launch.json").read_text())
        receipt = json.loads((directory / "receipt.json").read_text())
        tool = json.loads((directory / "profiler-provenance.json").read_text())
        check_hashes(counter["evidence_sha256"])
        if receipt["exit_code"] or receipt["timed_out"] or receipt["physical_indices"] != [4] or receipt["uuids"] != [gpu]:
            raise ValueError("Component counter capture receipt or allocation is invalid")
        if actual["status"] != "captured" or actual["implementation"] != mode or actual["tokens"] != diagnostic["tokens"]:
            raise ValueError("Component counter capture scope changed")
        if actual["case_sha256"] != sha(case) or actual["metadata_sha256"] != sha(metadata) or actual["metadata"] != json.loads(metadata.read_text()):
            raise ValueError("Counter diagnostic inputs differ from the actual SFT capture")
        if actual["tokens"] != case_tensors["query"].shape[-2] or actual["gpu"]["uuid"] != gpu.removeprefix("GPU-"):
            raise ValueError("Component sequence length or GPU UUID differs from SFT")
        if actual["source_sha256"] != sha(directory / "code/ncu_attention.py") or actual["driver"] != source_receipt["loaded_driver"]:
            raise ValueError("Component source snapshot or loaded driver changed")
        for name, digest in receipt["source_sha256"].items():
            if sha(directory / "code" / name) != digest:
                raise ValueError("Counter capture dependency snapshot changed")
        if actual["torch"] != source_result["torch"] or sha(Path(actual["metadata"]["source"])) != actual["metadata"]["source_sha256"]:
            raise ValueError("Counter capture precision framework or native attention source changed")
        command = launch["command"]
        options = {flag: command[command.index(flag) + 1] for flag in
                   ("--metrics", "--clock-control", "--cache-control", "--pipeline-boost-state", "--profile-from-start", "--replay-mode", "--cases", "--implementation")}
        if options != {"--metrics": ",".join(metrics), "--clock-control": "none", "--cache-control": "none",
                       "--pipeline-boost-state": "dynamic", "--profile-from-start": "off", "--replay-mode": "kernel",
                       "--cases": str(case.parent), "--implementation": mode}:
            raise ValueError("NCU metric/capture/clock controls changed")
        if command[0] != tool["entrypoint"] or sha(Path(tool["entrypoint"])) != tool["entrypoint_sha256"] or sha(Path(tool["binary"])) != tool["binary_sha256"] or "Version 2026.3.1.0" not in tool["version"]:
            raise ValueError("Counter profiler executable differs from its retained provenance")
        reference, candidate = [load_file(str(directory / name)) for name in ("native.safetensors", "candidate.safetensors")]
        if set(reference) != {"output", "query", "key", "value"} or set(reference) != set(candidate):
            raise ValueError("Missing component numerical tensors")
        if any(not torch.equal(reference[key].view(torch.uint8), candidate[key].view(torch.uint8)) or not torch.isfinite(candidate[key]).all() for key in reference):
            raise ValueError("Component raw output/gradient bytes are not exact and finite")
        expected_checks = {label: {key: True for key in reference} for label in
                           ("candidate_against_native", "latest_qualified_against_native")}
        expected_checks["captured_forward_against_native"] = {"output": True}
        if not torch.equal(reference["output"].view(torch.uint8), case_tensors["output"].view(torch.uint8)) or not actual["all_component_bytes_exact"] or actual["numerics"] != expected_checks:
            raise ValueError("Component numerical report does not match its saved tensors")
        raw = list(csv.DictReader((directory / "raw-metrics.csv").read_text().splitlines()))
        units, kernels = raw[0], raw[1:]
        if not kernels or any(units[key] != "byte" for key in metrics[:3]) or units[metrics[3]] != "ns" or any(float(row["profiler__replayer_passes"]) != 1 for row in kernels):
            raise ValueError("Component metrics have incorrect units or required replay")
        values = [{"kernel": row["Kernel Name"], "stream": row["Stream"], **{key: float(row[key]) for key in metrics}} for row in kernels]
        summed = {key: sum(row[key] for row in values) for key in metrics}
        if any(not math.isfinite(row[key]) or row[key] < 0 for row in values for key in metrics) or values != counter["kernels"] or summed != counter["summed_metrics"] or counter["kernel_count"] != len(kernels):
            raise ValueError("Component byte counters do not sum to the retained raw CSV")
        if summed[metrics[0]] + summed[metrics[1]] != summed[metrics[2]] or counter["implementation"] != mode or counter["tokens"] != actual["tokens"] or counter["diagnostic_roi_wall_seconds"] != actual["diagnostic_roi_wall_seconds"] or counter["replay_passes_per_kernel"] != 1 or counter["case_sha256"] != sha(case) or counter["gpu"] != actual["gpu"] or not math.isclose(counter["kernel_active_seconds"], summed[metrics[3]] / 1e9, rel_tol=1e-12) or not math.isclose(counter["component_dram_gbps_per_kernel_active_second"], summed[metrics[2]] / summed[metrics[3]], rel_tol=1e-12):
            raise ValueError("Component active-time bandwidth accounting changed")
        reports.append(actual)
        totals.append(summed)
    if diagnostic["after"] != reports[1] or diagnostic["replay_passes_per_kernel"] != 1 or not comparison["all_component_bytes_exact"] or not all(comparison["matched_checks"].values()):
        raise ValueError("Progress memory report differs from its exact single-pass comparison")
    if comparison["before"] != before.name or comparison["after"] != after.name or any(reports[0][key] != reports[1][key] for key in
            ("case_sha256", "metadata_sha256", "source_sha256", "torch", "cuda_visible_devices", "driver", "gpu", "tokens")):
        raise ValueError("Before/after component sources or comparison identities differ")
    for key in metrics:
        if comparison["metrics"][key] != {"before": totals[0][key], "after": totals[1][key],
                "change_percent": (totals[1][key] / totals[0][key] - 1) * 100}:
            raise ValueError("Progress memory byte-change formula is incorrect")


def check_full_update_diagnostic(diagnostic):
    if not diagnostic:
        return
    from compare import compare
    directory = OUTPUT / diagnostic["run"]
    report = json.loads((directory / "full-update-counters.json").read_text())
    companion = json.loads((directory / "full-update-evidence.json").read_text())
    check_hashes(diagnostic["evidence"])
    check_hashes(report["evidence_sha256"])
    check_hashes(companion["evidence_sha256"])
    if diagnostic["report"] != report or companion["counter_report_sha256"] != sha(directory / "full-update-counters.json"):
        raise ValueError("Full-update progress report differs from retained counters")
    reference = Path(report["comparison"]["baseline"]).parent
    probes, results = [], []
    for path, captured in ((reference, False), (directory, True)):
        probe = json.loads((path / "full-update-probe.json").read_text())
        result = json.loads((path / "worker/result.json").read_text())
        receipt = json.loads((path / "receipt.json").read_text())
        if receipt["exit_code"] or receipt["timed_out"] or receipt["physical_indices"] != [3] or receipt["uuids"] != [probe["cuda_visible_devices"]] or probe["gpu"]["uuid"] != receipt["uuids"][0].removeprefix("GPU-"):
            raise ValueError("Full-update GPU allocation or completion changed")
        if probe["status"] != "completed" or probe["capture"] != captured or probe["driver"] != receipt["loaded_driver"] or probe["worker_source_sha256"] != result["source_sha256"] or sha(path / "worker/result.json") != probe["worker_result_sha256"]:
            raise ValueError("Full-update worker/probe provenance changed")
        for name, digest in receipt["source_sha256"].items():
            if sha(path / "code" / name) != digest:
                raise ValueError("Full-update archived dependency changed")
        if sha(path / "code/full_update_counter_probe.py") != probe["source_sha256"] or sha(path / "code/sft.py") != probe["worker_source_sha256"]:
            raise ValueError("Full-update exact worker snapshot changed")
        tree = ast.parse((path / "code/sft.py").read_text())
        main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
        loop = next(node for node in main.body if isinstance(node, ast.For) and ast.unparse(node.target) == "repetition")
        anchors = {node.targets[0].id: node.lineno for node in loop.body if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id in ("start", "stop") and ast.unparse(node.value) == "energy.snapshot()"}
        included = [node for node in ast.walk(loop) if isinstance(node, ast.Call) and anchors["start"] < node.lineno < anchors["stop"]]
        if probe["boundary_lines"] != anchors or not {"hidden", "loss.backward", "optimizer.step", "torch.cuda.synchronize"}.issubset({ast.unparse(node.func) for node in included}):
            raise ValueError("Full-update AST boundaries omit training or optimizer work")
        fixture = Path(probe["worker_arguments"][probe["worker_arguments"].index("--inputs") + 1])
        inputs = json.loads(fixture.read_text())
        if sha(fixture) != result["inputs_sha256"] or probe["inputs_sha256"] != result["inputs_sha256"] or len(inputs["examples"]) != diagnostic["example_count"]:
            raise ValueError("Full-update global fixture changed")
        if result["world_size"] != 1 or result["model"] != "e2b" or result["softmax"] != "torch" or result["attention"] != "eager" or not result["trajectory"] or bool(result["diagnostic_timing"]) != captured or len(result["aggregate"]) != 2 or (captured and result["profiled_repetition"] != 2):
            raise ValueError("Full-update measurement protocol changed")
        rows = result["per_rank"][0]["rows"]
        if len(rows) != 3 or [row["optimizer_step"] for row in rows] != [1, 1, 2] or not rows[2]["nonzero_lora_a_gradient_count"] or rows[2]["input_tokens"] != diagnostic["input_tokens"] or rows[2]["target_tokens"] != diagnostic["target_tokens"]:
            raise ValueError("Full-update continuous optimizer or token accounting changed")
        if sum(len(example["input_ids"]) for example in inputs["examples"]) != diagnostic["input_tokens"] or sum(len(example["input_ids"]) - example["loss_start"] for example in inputs["examples"]) != diagnostic["target_tokens"]:
            raise ValueError("Full-update diagnostic token counts do not reproduce")
        probes.append(probe)
        results.append(result)
    if any(probes[0][key] != probes[1][key] for key in ("source_sha256", "worker_source_sha256", "inputs_sha256", "torch", "driver", "cuda_visible_devices", "gpu")):
        raise ValueError("Full-update native control uses different sources or hardware")
    import torch
    torch.set_num_threads(4)
    comparison = compare(reference / "worker", directory / "worker")
    comparison_keys = ("trajectory", "exact_loss_and_gradients", "loss_absolute_error", "per_gpu_gradients", "initial_adapter_bytes_verified", "matching_gpu_uuids")
    if any(comparison[key] != report["comparison"][key] for key in comparison_keys) or not comparison["exact_loss_and_gradients"] or comparison["eligible_unprofiled_timing"] or not all(comparison["trajectory"].values()):
        raise ValueError("Full-update raw gradients or final optimizer state differ from control")
    command = json.loads((directory / "launch.json").read_text())["command"]
    tool = json.loads((directory / "profiler-provenance.json").read_text())
    options = {flag: command[command.index(flag) + 1] for flag in ("--replay-mode", "--metrics", "--cache-control", "--clock-control", "--pipeline-boost-state")}
    metrics = ("dram__bytes_read.sum", "dram__bytes_write.sum", "dram__bytes.sum", "gpu__time_duration.sum")
    if options != {"--replay-mode": "app-range", "--metrics": ",".join(metrics), "--cache-control": "none", "--clock-control": "none", "--pipeline-boost-state": "dynamic"} or "--profile-from-start" in command or "--capture" not in command:
        raise ValueError("Full-update range/metric/clock controls changed")
    if command[0] != tool["entrypoint"] or sha(Path(tool["entrypoint"])) != tool["entrypoint_sha256"] or "Version 2026.3.1.0" not in tool["version"] or not tool["profiler-device"]["readable"]:
        raise ValueError("Full-update profiler executable or capability grant changed")
    raw = list(csv.DictReader((directory / "raw-metrics.csv").read_text().splitlines()))
    if len(raw) != 2 or any(raw[0][key] != "byte" for key in metrics[:3]) or raw[0][metrics[3]] != "ns" or float(raw[1]["profiler__replayer_passes"]) != 1 or raw[1]["Kernel Name"] != "range" or raw[1]["CC"] != "8.9" or raw[1]["Device"] != "0":
        raise ValueError("Full-update raw CSV is not one complete SM89 range/pass")
    values = {key: float(raw[1][key]) for key in metrics}
    if any(not math.isfinite(value) or value <= 0 for value in values.values()) or values != report["metrics"] or values[metrics[0]] + values[metrics[1]] != values[metrics[2]] or report["replay_passes_per_range"] != 1:
        raise ValueError("Full-update raw read/write counter accounting changed")
    expected = {"diagnostic_range_seconds": values[metrics[3]] / 1e9, "diagnostic_range_dram_gb_s": values[metrics[2]] / values[metrics[3]], "paired_unprofiled_roi_seconds": probes[0]["roi_wall_seconds"], "paired_unprofiled_effective_dram_gb_s": values[metrics[2]] / probes[0]["roi_wall_seconds"] / 1e9}
    if any(report[key] != value for key, value in expected.items()) or report["six_gpu_training_dram_gb_s"] is not None or (diagnostic["profiled_gpu"], diagnostic["gpu_count"], diagnostic["profiled_update"]) != (3, 1, 2):
        raise ValueError("Full-update paired estimate was relabeled or recomputed incorrectly")
    hardware = diagnostic["hardware_reference"]
    official = json.loads(Path(hardware["official_reference_path"]).read_text())
    measured = json.loads(Path(hardware["measured_reference_path"]).read_text())["metrics"]
    if hardware["official_vram_gb_s"] != official["gpus"]["RTX 4090"]["vram_gb_s"] or hardware["measured_reference_metric"] != "gpu3/vram_copy" or hardware["measured_vram_gb_s"] != measured["gpu3/vram_copy"]["median_rate"] / 1e9:
        raise ValueError("Full-update hardware reference differs from its calibration")


def check_changing_batch_diagnostic(diagnostic):
    if not diagnostic:
        return
    import torch
    from safetensors.torch import load_file
    from varying_input import BatchSchedule
    from prepare import load_protected, rejection_reason
    from compare import compare
    torch.set_num_threads(4)
    check_hashes(diagnostic["evidence"])
    fixture = Path(diagnostic["fixture_path"])
    document = json.loads(fixture.read_text())
    schedule = BatchSchedule(document)
    preparation = json.loads(fixture.with_name("sft_e2b_8k_varying_v1-report.json").read_text())
    check_hashes(document["provenance"])
    if sha(fixture) != diagnostic["fixture_sha256"] or preparation["output_sha256"] != sha(fixture) or diagnostic["scope"] != schedule.scope(12) or (diagnostic["batch_count"], diagnostic["unique_examples"], diagnostic["updates_per_run"]) != (6, 36, 12):
        raise ValueError("Changing-batch fixture or independent scope changed")
    protected = load_protected()
    windows = Path(document["source_dataset"]).read_text().splitlines(keepends=True)
    validation = [json.loads(line)["source"] for line in (ROOT / "data/sft_seed/validation.jsonl").read_text().splitlines() if line.strip()]
    training = [json.loads(line)["source"] for line in (ROOT / "data/sft_seed/train.jsonl").read_text().splitlines() if line.strip()]
    identity = lambda source: tuple(source[key] for key in ("dataset_id", "revision", "record_id"))
    admitted, held, held_instances = {identity(s): s for s in training}, {identity(s) for s in validation}, {s["instance_id"] for s in validation}
    examples = [example for batch in schedule.batches for example in batch["examples"]]
    if len({e["source"]["instance_id"] for e in examples}) != 36 or len(protected["ids"]) != 129:
        raise ValueError("Changing-batch unique instances or canonical task index changed")
    for example in examples:
        line = windows[example["source_line"] - 1]
        row, source = json.loads(line), example["source"]
        if hashlib.sha256(line.encode()).hexdigest() != example["source_line_sha256"] or row["source"] != source or rejection_reason(row, protected) is not None or identity(source) not in admitted or admitted[identity(source)] != source or identity(source) in held or source["instance_id"] in held_instances or example["canonical_task_number"] is not None:
            raise ValueError("Changing-batch source is altered, noncanonical or overlaps protected/validation data")
        if (row["token_count"], row["loss_start"], row["target_tokens"]) != (len(example["input_ids"]), example["loss_start"], example["target_tokens"]):
            raise ValueError("Changing-batch frozen token mask differs from its admitted source")
    references = json.loads(Path(__file__).with_name("references.json").read_text())
    nominal = [references["gpus"][name]["dense_bf16_fp32_acc_tflops"] * 1e12 for name in references["installed"]["training_gpu_models"]]
    by_label = {record["label"]: record for record in diagnostic["records"]}
    for failure in diagnostic.get("failures", []):
        directory = OUTPUT / failure["label"]
        receipt_path, log_path = directory / "receipt.json", directory / "log.txt"
        receipt, text = json.loads(receipt_path.read_text()), log_path.read_text()
        before_warmup_oom = "torch.OutOfMemoryError: CUDA out of memory" in text and '"event": "step"' not in text
        expected_scope = "Changing-batch CUDA OOM before a completed warmup; no performance point" if before_warmup_oom else "Failed changing-batch launch; no performance point"
        if not receipt["exit_code"] or failure["exit_code"] != receipt["exit_code"] or failure["timed_out"] != receipt["timed_out"] or failure["receipt_path"] != str(receipt_path) or failure["log_path"] != str(log_path) or failure["scope"] != expected_scope or failure["label"] in by_label or (directory / "worker/result.json").exists() or receipt["command"][receipt["command"].index("--repeats") + 1] != "12":
            raise ValueError("Failed changing-batch launch was mislabeled or plotted as a performance point")
        for name in ("sft.py", "varying_input.py", "selective_checkpointing.py"):
            if sha(directory / "code" / name) != receipt["source_sha256"][name]:
                raise ValueError("Failed changing-batch source snapshot changed")
    for record in diagnostic["records"]:
        directory, worker = OUTPUT / record["label"], OUTPUT / record["label"] / "worker"
        result, receipt = [json.loads(path.read_text()) for path in (worker / "result.json", directory / "receipt.json")]
        if receipt["exit_code"] or receipt["timed_out"] or receipt["physical_indices"] != list(range(6)) or result["uuids"] != receipt["uuids"] or result["inputs_sha256"] != sha(fixture) or result["measurement_scope"] != schedule.scope(12) or result["input_schedule_format"] != "sft_varying_batches_v1" or result["world_size"] != 6 or not result["trajectory"] or result["diagnostic_timing"] or result["campaign_mutations"]:
            raise ValueError("Changing-batch run allocation, protocol or completion changed")
        for name, digest in receipt["source_sha256"].items():
            if sha(directory / "code" / name) != digest:
                raise ValueError("Changing-batch dependency snapshot changed")
        if sha(directory / "code/sft.py") != result["source_sha256"] or sha(directory / "code/varying_input.py") != result["input_helper_sha256"] or result["useful_model_training_flops_estimate"] is not None:
            raise ValueError("Changing-batch source/helper or useful-work coverage changed")
        source = ast.parse((directory / "code/sft.py").read_text())
        loss = next(node for node in ast.walk(source) if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "loss" for target in node.targets))
        current = next(node for node in ast.walk(source) if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "(data, tensors)")
        if ast.unparse(loss.value) != "-logprobs.sum() * world / data['global_target_tokens']" or ast.unparse(current.value) != "(schedule.batches[batch_index], batch_tensors[batch_index])" or current.lineno >= loss.lineno:
            raise ValueError("Changing-batch loss does not use the current global target normalizer")
        if len(result["aggregate"]) != 12 or len(result["per_rank"]) != 6 or not all(rank["initial_adapter_sha256"] for rank in result["per_rank"]) or len({rank["initial_adapter_sha256"] for rank in result["per_rank"]}) != 1:
            raise ValueError("Changing-batch training state is incomplete or initialization differs")
        for rank in result["per_rank"]:
            index, rows = rank["rank"], rank["rows"]
            if len(rows) != 13 or rank["arithmetic"]["executed_covered_matrix_flops"] is not None or rank["arithmetic"]["useful_model_training_flops_estimate"] is not None:
                raise ValueError("Changing-batch warmup matrix observation was extrapolated across updates")
            for repetition, row in enumerate(rows):
                batch_index = schedule.index(repetition)
                batch, example = schedule.batches[batch_index], schedule.batches[batch_index]["examples"][index]
                if row["repetition"] != repetition or row["batch_index"] != batch_index or row["batch_sha256"] != schedule.hashes[batch_index] or row["input_tokens"] != len(example["input_ids"]) or row["target_tokens"] != example["target_tokens"] or row["global_input_tokens"] != batch["global_input_tokens"] or row["global_target_tokens"] != batch["global_target_tokens"] or row["optimizer_step"] != max(1, repetition) or (repetition >= 2 and not row["nonzero_lora_a_gradient_count"]):
                    raise ValueError("Changing-batch per-rank schedule, tokens or optimizer advancement changed")
                if row["useful_model_training_flops_estimate"] != row["useful_linear_head_lora_ple_flops"] + row["algorithmic_attention_forward_and_backward_flops_estimate"]:
                    raise ValueError("Changing-batch useful FLOPs do not sum to their actual row components")
            gradients = load_file(str(worker / f"rank{index}.gradients.safetensors"))
            state = load_file(str(worker / f"rank{index}.training-state.safetensors"))
            digest = hashlib.sha256()
            for parameter in range(len(rank["parameter_names"])):
                value = gradients[f"parameter_{parameter}"]
                digest.update(value.view(torch.uint8).numpy().tobytes())
                if int(state[f"optimizer_{parameter}_step"]) != 12:
                    raise ValueError("Changing-batch final AdamW state did not reach update 12")
            if digest.hexdigest() != rows[1]["gradient_sha256"] or any(not torch.isfinite(value).all() for value in [*gradients.values(), *state.values()]):
                raise ValueError("Changing-batch saved gradient digest or finite final state changed")
            scope, loop = record["scopes"][str(index)], rank["measured_loop_energy"]
            inputs, targets = sum(r["input_tokens"] for r in rows[1:]), sum(r["target_tokens"] for r in rows[1:])
            work = sum(r["useful_model_training_flops_estimate"] for r in rows[1:])
            expected = {"input_tokens_per_second": inputs / loop["seconds"], "target_tokens_per_second": targets / loop["seconds"], "gpu_joules": loop["joules"], "input_tokens_per_joule": inputs / loop["joules"] if loop["joules"] else None, "estimated_useful_mfu_pct": 100 * work / loop["seconds"] / nominal[index], "useful_model_training_flops_estimate_total": work}
            if any(not math.isclose(scope[key], value, rel_tol=1e-12) if value is not None else scope[key] is not None for key, value in expected.items()):
                raise ValueError("Changing-batch per-GPU loop rates or energy do not reproduce")
            keys = ("repetition", "batch_index", "batch_sha256", "input_tokens", "target_tokens", "useful_model_training_flops_estimate")
            updates = [{**{key: row[key] for key in keys}, "input_tokens_per_second": row["input_tokens"] / row["step_seconds"]} for row in rows[1:]]
            if scope["updates"] != updates or scope.get("training_dram_gb_s") is not None or scope.get("covered_matrix_flops") is not None:
                raise ValueError("Changing-batch GPU points or unmeasured coverage changed")
        totals, loop = schedule.totals(12), result["measured_loop"]
        work = sum(row["useful_model_training_flops_estimate"] for rank in result["per_rank"] for row in rank["rows"][1:])
        seconds = max(rank["measured_loop_energy"]["seconds"] for rank in result["per_rank"])
        joules = sum(rank["measured_loop_energy"]["joules"] for rank in result["per_rank"])
        if loop["seconds"] != seconds or loop["joules"] != joules or loop["input_tokens"] != totals["global_input_tokens"] or loop["target_tokens"] != totals["global_target_tokens"] or loop["useful_model_training_flops_estimate_total"] != work or not math.isclose(loop["estimated_mfu_pct_of_nominal_dense_bf16"], 100 * work / seconds / sum(nominal), rel_tol=1e-12):
            raise ValueError("Changing-batch overall covering interval, tokens, work or energy changed")
        overall = record["scopes"]["overall"]
        expected = {"input_tokens_per_second": totals["global_input_tokens"] / seconds, "target_tokens_per_second": totals["global_target_tokens"] / seconds, "gpu_joules": joules, "input_tokens_per_joule": totals["global_input_tokens"] / joules, "estimated_useful_mfu_pct": 100 * work / seconds / sum(nominal), "useful_model_training_flops_estimate_total": work}
        if any(not math.isclose(overall[key], value, rel_tol=1e-12) for key, value in expected.items()) or overall.get("training_dram_gb_s") is not None or overall.get("covered_matrix_flops") is not None:
            raise ValueError("Changing-batch overall plotted rates or coverage changed")
        if overall["updates"] != [{key: row[key] for key in (*keys, "input_tokens_per_second")} for row in result["aggregate"]]:
            raise ValueError("Changing-batch overall points differ from their current batch")
        for repetition, aggregate in enumerate(result["aggregate"], 1):
            rows = [rank["rows"][repetition] for rank in result["per_rank"]]
            batch = schedule.batches[schedule.index(repetition)]
            if aggregate["batch_sha256"] != schedule.hashes[schedule.index(repetition)] or aggregate["input_tokens"] != batch["global_input_tokens"] or aggregate["target_tokens"] != batch["global_target_tokens"] or aggregate["step_seconds"] != max(row["step_seconds"] for row in rows) or aggregate["joules"] != sum(row["energy"]["joules"] for row in rows) or aggregate["useful_model_training_flops_estimate"] != sum(row["useful_model_training_flops_estimate"] for row in rows) or not math.isclose(aggregate["input_tokens_per_second"] * aggregate["step_seconds"], batch["global_input_tokens"], rel_tol=1e-12):
                raise ValueError("Changing-batch aggregate differs from actual scheduled per-rank work")
        if record["comparison"]:
            recorded = record["comparison"]
            current = compare(Path(recorded["baseline"]), worker)
            baseline = Path(recorded["baseline"]).parent.name
            failed = not current["exact_loss_and_gradients"] or baseline in by_label and by_label[baseline]["native_reference_gate"] not in ("reference", "exact")
            if record.get("native_reference_comparison"):
                native_recorded = json.loads((worker / "native-reference-comparison.json").read_text())
                native_current = compare(Path(native_recorded["baseline"]), worker)
                if record["native_reference_comparison"] != native_recorded or any(native_current[key] != native_recorded[key] for key in ("trajectory", "exact_loss_and_gradients", "loss_absolute_error")):
                    raise ValueError("Changing-batch direct native trajectory gate changed")
                failed |= not native_current["exact_loss_and_gradients"]
            expected_gate = "failed" if failed else "exact" if baseline in by_label else "unverified"
            expected_diagnostic = "exact diagnostic" if expected_gate == "exact" else "exact diagnostic failed"
            expected_status = "numerically qualified" if expected_gate == "exact" else "provisional"
            if any(current[key] != recorded[key] for key in ("trajectory", "exact_loss_and_gradients", "loss_absolute_error")) or not current["eligible_unprofiled_timing"] or record["status"] != expected_status:
                raise ValueError("Changing-batch numerical trajectory or unprofiled timing gate changed")
            if record["native_reference_gate"] != expected_gate or record["exact_diagnostic"] != expected_diagnostic:
                raise ValueError("Changing-batch exact diagnostic does not match its native ancestry")
        elif record["status"] != "reference" or record["native_reference_gate"] != "reference" or result["softmax"] != "torch":
            raise ValueError("Changing-batch native reference was misclassified")
    check_qualification(diagnostic["records"])


def main():
    data = json.loads((OUTPUT / "metrics.json").read_text())
    fixtures = {sha(p): json.loads(p.read_text()) for p in (OUTPUT / "inputs").glob("sft_*.json")}
    checked, gaps, diagnostic_checks = [], [], []
    for record in data["runs"]:
        for source in record["evidence"]:
            if sha(Path(source["path"])) != source["sha256"]:
                raise ValueError(f"Evidence changed: {source['path']}")
        if record["cohort"]["workload"] != "SFT":
            continue
        directory = OUTPUT / record["label"]
        result = json.loads((directory / "result.json").read_text())
        receipt = json.loads((directory / "receipt.json").read_text())
        fixture = fixtures[result["inputs_sha256"]]
        if receipt["exit_code"] != 0 or receipt["timed_out"] or result["campaign_mutations"]:
            raise ValueError(f"Run did not close cleanly: {record['label']}")
        if result["uuids"] != receipt["uuids"] or any(i not in range(6) for i in receipt["physical_indices"]):
            raise ValueError("GPU allocation changed or included the excluded GPU")
        for repetition, aggregate in enumerate(result["aggregate"], 1):
            rows = [r["rows"][repetition] for r in result["per_rank"]]
            if any(len(r["rows"]) != len(result["aggregate"]) + 1 for r in result["per_rank"]):
                raise ValueError("Incomplete rank repetitions")
            if sum(r["input_tokens"] for r in rows) != fixture["global_input_tokens"] or sum(r["target_tokens"] for r in rows) != fixture["global_target_tokens"]:
                raise ValueError("Global input or supervised token count changed")
            if abs(aggregate["input_tokens_per_second"] * aggregate["step_seconds"] - fixture["global_input_tokens"]) > 1e-6:
                raise ValueError("Overall throughput does not match the common interval")
            if aggregate["joules"] is not None and abs(sum(r["energy"]["joules"] for r in rows) - aggregate["joules"]) > 1e-6:
                raise ValueError("Per-GPU energy does not sum to the aggregate")
            if result.get("trajectory"):
                if any(r["optimizer_step"] != repetition or (repetition >= 2 and r["nonzero_lora_a_gradient_count"] == 0) for r in rows):
                    raise ValueError("Continuous optimizer did not advance or LoRA A stayed inactive")
        if result.get("measured_loop"):
            loop = result["measured_loop"]
            if abs(loop["input_tokens_per_second"] * loop["seconds"] - fixture["global_input_tokens"] * len(result["aggregate"])) > 1e-5:
                raise ValueError("Loop average does not match the covering interval")
        if result.get("trajectory") and record.get("comparison"):
            from compare import compare
            measured_comparison = compare(Path(record["comparison"]["baseline"]), directory)
            if any(measured_comparison[k] != record["comparison"][k] for k in ("trajectory", "exact_loss_and_gradients", "loss_absolute_error")):
                raise ValueError("Continuous comparison no longer matches gradients/adapters/optimizer")
        window_path = directory / "window-analysis.json"
        if window_path.exists():
            window = json.loads(window_path.read_text())
            if window["measured_loop_comparison"] != record["comparison"]["measured_loop"]:
                raise ValueError("Window analysis differs from its recorded loop comparison")
            if window["status"].startswith("EXACT") != record["comparison"]["exact_loss_and_gradients"]:
                raise ValueError("Window analysis reports a different numerical gate")
            if len(window["per_gpu"]) != result["world_size"]:
                raise ValueError("Window analysis has incomplete GPU reports")
            for reported, rank in zip(window["per_gpu"], result["per_rank"]):
                if reported["rank"] != rank["rank"] or reported["covered_matrix_flops"] != rank["arithmetic"]["executed_covered_matrix_flops"]:
                    raise ValueError("Window analysis matrix work differs from the rank report")
                if "cache_projection_count" in reported and reported["cache_projection_count"] != sum(len(v) for v in rank["checkpoint_cache"]["projections"].values()):
                    raise ValueError("Window analysis cache selection differs from the rank report")
            for source in window["evidence"]:
                if sha(Path(source["path"])) != source["sha256"]:
                    raise ValueError("Window analysis source evidence changed")
        if result.get("checkpoint_cache", "none") != "none":
            for rank in result["per_rank"]:
                if any(not row["checkpoint_cache_observation"]["reused_calls"] for row in rank["rows"]):
                    raise ValueError("Selective checkpoint cache was inactive")
            if record.get("comparison"):
                reference = json.loads((Path(record["comparison"]["baseline"]) / "result.json").read_text())
                if all(reference.get(k) == result.get(k) for k in ("softmax", "attention", "assignment")):
                    for before, after in zip(reference["per_rank"], result["per_rank"]):
                        avoided = after["rows"][0]["checkpoint_cache_observation"]["avoided_matrix_flops"]
                        prior = before["rows"][0].get("checkpoint_cache_observation", {}).get("avoided_matrix_flops", 0)
                        observed = before["arithmetic"]["executed_covered_matrix_flops"] - after["arithmetic"]["executed_covered_matrix_flops"]
                        if observed != avoided - prior or before["arithmetic"]["useful_model_training_flops_estimate"] != after["arithmetic"]["useful_model_training_flops_estimate"]:
                            raise ValueError("Cached GEMMs did not match the work avoided, or useful FLOPs changed")
        snapshot = directory / "code/sft.py"
        if snapshot.exists():
            if sha(snapshot) != result["source_sha256"]:
                raise ValueError("Worker snapshot differs from its recorded source hash")
            for name, digest in receipt.get("source_sha256", {}).items():
                if sha(directory / "code" / name) != digest:
                    raise ValueError(f"Recorded source snapshot changed: {name}")
        else:
            gaps.append({"run": record["label"], "missing": "worker source snapshot; contemporaneous SHA retained"})
        if not record["telemetry_available"]:
            gaps.append({"run": record["label"], "missing": "raw NVML telemetry; phase/energy report retained"})
        if not result.get("useful_model_training_flops_estimate"):
            gaps.append({"run": record["label"], "missing": "qualified useful FLOP estimate; MFU is null"})
        if result.get("useful_model_training_flops_estimate") and sum(r["arithmetic"]["useful_model_training_flops_estimate"] for r in result["per_rank"]) != result["useful_model_training_flops_estimate"]:
            raise ValueError("Per-GPU useful FLOPs do not sum to the overall work")
        checked.append({"label": record["label"], "timed_repeats": len(result["aggregate"]),
                        "physical_gpus": receipt["physical_indices"], "candidate_status": record["candidate_status"]})
    for suffix in ["", "_8k"]:
        a, b = [json.loads((OUTPUT / f"inputs/sft_{name}{suffix}.json").read_text()) for name in ["31b", "e2b"]]
        if [(e["input_ids"], e["loss_start"]) for e in a["examples"]] != [(e["input_ids"], e["loss_start"]) for e in b["examples"]]:
            raise ValueError("Cross-model token IDs or supervision masks differ")
    for diagnostic in data.get("diagnostic_runs", []):
        if diagnostic["label"] in [r["label"] for r in data["runs"]]:
            raise ValueError("Profiled measured update appeared in performance graphs")
        for source in diagnostic["evidence"]:
            if sha(Path(source["path"])) != source["sha256"]:
                raise ValueError("Diagnostic evidence changed")
            if Path(source["path"]).name == "attention-bottleneck-analysis.json":
                analysis = json.loads(Path(source["path"]).read_text())
                for item in analysis["evidence"]:
                    if sha(Path(item["path"])) != item["sha256"]:
                        raise ValueError("Attention attribution source changed")
        directory = OUTPUT / diagnostic["label"]
        result = json.loads((directory / "result.json").read_text())
        receipt = json.loads((directory / "receipt.json").read_text())
        if not result["diagnostic_timing"] or not result["profiled_repetition"] or receipt["exit_code"] or result["campaign_mutations"]:
            raise ValueError("Diagnostic receipt or profiling scope is invalid")
        if result["uuids"] != receipt["uuids"] or any(i not in range(6) for i in receipt["physical_indices"]):
            raise ValueError("Diagnostic GPU allocation changed")
        if sha(directory / "code/sft.py") != result["source_sha256"]:
            raise ValueError("Diagnostic worker snapshot changed")
        for name, digest in receipt.get("source_sha256", {}).items():
            if sha(directory / "code" / name) != digest:
                raise ValueError("Diagnostic source snapshot changed")
        comparison_path = directory / "comparison.json"
        if comparison_path.exists():
            from compare import compare
            recorded = json.loads(comparison_path.read_text())
            current = compare(Path(recorded["baseline"]), directory)
            if current["eligible_unprofiled_timing"] or any(current[k] != recorded[k] for k in
                    ("trajectory", "exact_loss_and_gradients", "loss_absolute_error")):
                raise ValueError("Diagnostic state comparison or timing exclusion changed")
    ui_path = OUTPUT / "ui-validation.json"
    if ui_path.exists():
        ui = json.loads(ui_path.read_text())
        if ui["status"] != "pass" or ui["dashboard_sha256"] != sha(OUTPUT / "dashboard.html"):
            raise ValueError("UI validation is stale or failed")
    progress_ui = OUTPUT / "progress-ui-validation.json"
    if progress_ui.exists():
        validation = json.loads(progress_ui.read_text())
        if validation["status"] != "pass" or validation["html_sha256"] != sha(OUTPUT / "progress.html") or validation["data_sha256"] != sha(OUTPUT / "progress.json"):
            raise ValueError("Progress UI validation is stale or failed")
        progress = json.loads((OUTPUT / "progress.json").read_text())
        check_qualification(progress["runs"])
        for run in progress["runs"]:
            for source in run["evidence"]:
                if sha(Path(source["path"])) != source["sha256"]:
                    raise ValueError("Progress evidence changed")
            if any(scope["training_dram_gb_s"] is not None for scope in run["scopes"].values()):
                raise ValueError("Component counters were substituted for whole-training DRAM bandwidth")
        check_attention_diagnostic(progress.get("attention_diagnostic"), data)
        check_memory_diagnostic(progress.get("memory_diagnostic"), data)
        check_full_update_diagnostic(progress.get("full_update_diagnostic"))
        check_changing_batch_diagnostic(progress.get("changing_batch_diagnostic"))
        if progress.get("attention_diagnostic"):
            diagnostic_checks.append("attention trace attribution and kernel union")
        if progress.get("memory_diagnostic"):
            diagnostic_checks.append("single-pass component DRAM counters, raw numerical tensors and matched byte-change formula")
        if progress.get("full_update_diagnostic"):
            diagnostic_checks.append("single-GPU complete update range counters, exact continuous native control and separate-execution bandwidth estimate")
        if progress.get("changing_batch_diagnostic"):
            diagnostic_checks.append("separate changing-batch schedule, canonical 36 examples, current loss normalization, native numerical trajectory and loop accounting")
        diagnostic_checks.append("whole-training DRAM bandwidth remains unmeasured")
        diagnostic = progress.get("diagnostic")
        if diagnostic:
            for source in diagnostic["evidence"]:
                if sha(Path(source["path"])) != source["sha256"]:
                    raise ValueError("Progress diagnostic evidence changed")
    report = {"verified_utc": datetime.now(timezone.utc).isoformat(), "status": "pass", "ui_checked": ui_path.exists(),
              "historical_grpo_updates": len(data["runs"]) - len(checked),
              "new_sft_runs": len(checked), "timed_sft_steps": sum(r["timed_repeats"] for r in checked),
              "profiled_measured_runs_excluded": len(data.get("diagnostic_runs", [])),
              "checks": ["evidence hashes", "completed receipts", "GPU UUID allocation", "fixed global tokens and masks",
                         "throughput interval", "continuous optimizer advancement", "continuous gradients and final training state", "summed board energy", "summed useful FLOPs", "available worker snapshots", "cross-model exact token IDs"] + diagnostic_checks,
              "known_provenance_gaps": gaps, "runs": checked,
              "artifacts": [{"path": str(OUTPUT / name), "sha256": sha(OUTPUT / name)}
                            for name in ["metrics.json", "dashboard.html", "overview.png", "overview.svg"] +
                            (["ui-validation.json", "dashboard-preview.png", "per-gpu-preview.png"] if ui_path.exists() else []) +
                            (["progress.json", "progress.html", "progress-ui-validation.json"] if progress_ui.exists() else [])],
              "limits": "This validates measurement accounting and provenance; it does not establish model convergence, a universal hardware maximum or whole-cycle GRPO throughput."}
    (OUTPUT / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ["status", "historical_grpo_updates", "new_sft_runs", "timed_sft_steps", "known_provenance_gaps"]}, indent=2))


if __name__ == "__main__":
    main()
