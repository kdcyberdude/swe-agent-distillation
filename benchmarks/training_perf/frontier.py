"""Evidence-linked E2B optimization trajectory and four resource axes."""
from datetime import datetime, timezone
import base64
import hashlib
import json
from pathlib import Path
import statistics

from dashboard import collect, diagnostic_runs, evidence, OLD, OUTPUT


def median(values):
    return statistics.median(values) if values and all(v is not None for v in values) else None


def annotate_qualification(records):
    """Separate repeatability, the native numerical contract, and training quality."""
    groups = {}
    for record in records:
        directory = OUTPUT / record["label"]
        receipt = json.loads((directory / "receipt.json").read_text())
        hashes = {name: receipt.get("source_sha256", {}).get(name) for name in
            ("sft.py", "varying_input.py", "fused_softmax.py", "window_attention.py", "window_vjp.cu", "window_softmax.cu", "selective_checkpointing.py")}
        source = directory / "code/sft.py"
        text = source.read_text() if source.exists() else ""
        if "from varying_input import" not in text:
            hashes.pop("varying_input.py")  # An archived helper that the worker does not import is irrelevant.
        hashes = {name: digest if (directory / "code" / name).exists() else None for name, digest in hashes.items()}
        seed = 7 if "torch.manual_seed(7)" in text else None
        key = json.dumps([record.get("cohort"), record.get("protocol"), receipt["uuids"],
            record.get("repeat_count", 12), record["configuration"], hashes, seed,
            record["label"] if not all(hashes.values()) else None], sort_keys=True)
        groups.setdefault(key, []).append(record)
        diagnostic = record["exact_diagnostic"]
        record["qualification"] = {
            "repeatability": {"status": "single capture", "matching_run_labels": [], "seed": seed,
                "scope": "Same frozen input, protocol, GPU allocation and worker/kernel hashes; no cross-seed claim"},
            "numerical_accuracy": {"status": "native contract preserved" if diagnostic == "exact diagnostic" else
                "reference" if diagnostic == "reference" else "differences observed",
                "exact_diagnostic": diagnostic, "higher_precision_accuracy": "unmeasured"},
            "training_quality": {"status": "unmeasured"}}
    for group in groups.values():
        for record in group:
            repeatability = record["qualification"]["repeatability"]
            repeatability["matching_run_labels"] = [other["label"] for other in group if other is not record]
            if len(group) > 1:
                repeatability["status"] = "repeated matching captures"


def memory_diagnostic(candidates):
    comparisons = sorted(OUTPUT.glob("*/ncu-attention-byte-comparison.json"),
        key=lambda path: json.loads((path.parent / "receipt.json").read_text())["started_utc"])
    if not comparisons:
        return None
    path = comparisons[-1]
    comparison = json.loads(path.read_text())
    before_path = OUTPUT / comparison["before"]
    after_path = OUTPUT / comparison["after"]
    after = json.loads((after_path / "ncu-attention.json").read_text())
    if not comparison["all_component_bytes_exact"] or not all(comparison["matched_checks"].values()):
        raise ValueError("Memory diagnostic has not passed its matched exact component gate")
    matches = []
    for candidate in candidates:
        directory = OUTPUT / candidate["label"]
        result = json.loads((directory / "result.json").read_text())
        if not result.get("trajectory") or result["world_size"] != 6:
            continue
        for case in directory.glob("**/local.safetensors"):
            if hashlib.sha256(case.read_bytes()).hexdigest() == after["case_sha256"]:
                matches.append((candidate, case, result))
    if len(matches) != 1:
        raise ValueError("Memory diagnostic must identify one retained SFT input by its SHA")
    source, case, result = matches[0]
    uuid = after["cuda_visible_devices"]
    gpu = result["uuids"].index(uuid)
    if gpu != 4 or result["per_rank"][gpu]["rows"][0]["input_tokens"] != after["tokens"]:
        raise ValueError("Memory diagnostic GPU or sequence differs from its SFT source")
    metadata_path = case.with_suffix(".json")
    if hashlib.sha256(metadata_path.read_bytes()).hexdigest() != after["metadata_sha256"]:
        raise ValueError("Memory diagnostic case metadata changed")
    sources = [path, case, metadata_path, OUTPUT / source["label"] / "result.json", OUTPUT / source["label"] / "receipt.json"]
    for name, sha in comparison["evidence_sha256"].items():
        raw = Path(name)
        if evidence(raw)["sha256"] != sha:
            raise ValueError("Memory comparison evidence changed")
        sources.append(raw)
    for directory in (before_path, after_path):
        counter = json.loads((directory / "ncu-attention-counters.json").read_text())
        if counter["replay_passes_per_kernel"] != 1:
            raise ValueError("Memory diagnostic requires one counter pass per kernel")
        sources.extend(directory / name for name in ("launch.json", "receipt.json", "code/ncu_attention.py",
            "code/window_attention.py", "code/window_vjp.cu", "code/window_vjp.py",
            "code/window_softmax.cu", "code/window_softmax.py", "code/fused_softmax.py",
            "native.safetensors", "candidate.safetensors"))
    return {"run": after_path.name, "before_run": before_path.name, "source_sft_run": source["label"],
        "cohort": source["cohort"], "profiled_gpu": gpu, "tokens": after["tokens"],
        "case_path": str(case), "metadata_path": str(metadata_path),
        "before_implementation": json.loads((before_path / "ncu-attention.json").read_text())["implementation"],
        "after_implementation": after["implementation"], "comparison": comparison, "after": after,
        "replay_passes_per_kernel": 1, "evidence": [evidence(p) for p in dict.fromkeys(sources)],
        "evidence_href": f"./{path.parent.name}/{path.name}"}


def full_update_diagnostic(refs, hardware):
    paths = sorted(OUTPUT.glob("*/full-update-counters.json"),
        key=lambda path: json.loads((path.parent / "receipt.json").read_text())["started_utc"])
    if not paths:
        return None
    path = paths[-1]
    report = json.loads(path.read_text())
    directory = path.parent
    companion_path = directory / "full-update-evidence.json"
    companion = json.loads(companion_path.read_text())
    result = json.loads((directory / "worker/result.json").read_text())
    receipt = json.loads((directory / "receipt.json").read_text())
    probe = json.loads((directory / "full-update-probe.json").read_text())
    if (receipt["exit_code"] != 0 or receipt["timed_out"] or receipt["physical_indices"] != [3]
            or result["world_size"] != 1 or result["softmax"] != "torch" or not result["diagnostic_timing"]
            or probe["profiled_repetition"] != 2 or report["replay_passes_per_range"] != 1
            or not report["comparison"]["exact_loss_and_gradients"]
            or report["comparison"]["eligible_unprofiled_timing"] or report["six_gpu_training_dram_gb_s"] is not None):
        raise ValueError("Full-update counter scope or exact diagnostic gate changed")
    fixture = OUTPUT / "inputs/sft_e2b.json"
    inputs = json.loads(fixture.read_text())
    if result["inputs_sha256"] != evidence(fixture)["sha256"] or len(inputs["examples"]) != 6:
        raise ValueError("Full-update diagnostic short-context input changed")
    row = result["per_rank"][0]["rows"][2]
    sources = [path, companion_path, fixture]
    if companion["counter_report_sha256"] != evidence(path)["sha256"]:
        raise ValueError("Full-update companion counter hash changed")
    for mapping in (report["evidence_sha256"], companion["evidence_sha256"]):
        for name, digest in mapping.items():
            source = Path(name)
            if evidence(source)["sha256"] != digest:
                raise ValueError("Full-update retained evidence changed")
            sources.append(source)
    reference_path = Path(__file__).with_name("references.json")
    calibration_path = OLD / "patched615_pt/summary.json"
    sources += [reference_path, calibration_path]
    model = refs["installed"]["training_gpu_models"][3]
    return {"run": directory.name, "profiled_gpu": 3, "gpu_count": 1, "profiled_update": 2,
        "input_tokens": row["input_tokens"], "target_tokens": row["target_tokens"], "example_count": 6,
        "report": report, "hardware_reference": {"official_vram_gb_s": refs["gpus"][model]["vram_gb_s"],
            "measured_vram_gb_s": hardware["gpu3/vram_copy"]["median_rate"] / 1e9,
            "official_reference_path": str(reference_path), "measured_reference_path": str(calibration_path),
            "measured_reference_metric": "gpu3/vram_copy"},
        "evidence": [evidence(source) for source in dict.fromkeys(sources)],
        "evidence_href": f"./{directory.name}/{path.name}"}


def changing_batch_diagnostic(refs):
    from varying_input import BatchSchedule

    records, failures, sources = [], [], []
    fixture = OUTPUT / "inputs/sft_e2b_8k_varying_v1.json"
    if not fixture.exists():
        return None
    document = json.loads(fixture.read_text())
    schedule = BatchSchedule(document)
    fixture_sha = evidence(fixture)["sha256"]
    for path in OUTPUT.glob("e2b_six_varying*/worker/result.json"):
        worker, directory = path.parent, path.parent.parent
        receipt_path = directory / "receipt.json"
        if not receipt_path.exists():
            continue
        receipt = json.loads(receipt_path.read_text())
        if receipt["exit_code"] != 0 or receipt["timed_out"]:
            continue
        result = json.loads(path.read_text())
        if result.get("diagnostic_timing") or len(result["aggregate"]) != 12:
            continue
        if (result.get("input_schedule_format") != "sft_varying_batches_v1" or result["inputs_sha256"] != fixture_sha
                or result["measurement_scope"] != schedule.scope(12) or result["model"] != "e2b"
                or not result["trajectory"] or result["world_size"] != 6 or len(result["aggregate"]) != 12
                or result["diagnostic_timing"] or receipt["physical_indices"] != list(range(6))
                or result["uuids"] != receipt["uuids"] or len(result["per_rank"]) != 6):
            raise ValueError("Changing-batch run does not match its frozen separate diagnostic scope")
        comparison_path = worker / "comparison.json"
        comparison = json.loads(comparison_path.read_text()) if comparison_path.exists() else None
        if not comparison and result["softmax"] != "torch":
            continue
        if comparison and comparison["inputs_sha256"] != fixture_sha:
            raise ValueError("Changing-batch comparison fixture differs")
        nominal = [refs["gpus"][model]["dense_bf16_fp32_acc_tflops"]
                   for model in refs["installed"]["training_gpu_models"]]
        scopes = {}
        for rank in result["per_rank"]:
            index, rows = rank["rank"], rank["rows"]
            if len(rows) != 13 or not rank["initial_adapter_sha256"]:
                raise ValueError("Changing-batch rank trajectory is incomplete")
            for repetition, row in enumerate(rows):
                batch_index = schedule.index(repetition)
                example = schedule.batches[batch_index]["examples"][index]
                if (row["batch_index"] != batch_index or row["batch_sha256"] != schedule.hashes[batch_index]
                        or row["input_tokens"] != len(example["input_ids"]) or row["target_tokens"] != example["target_tokens"]
                        or row["useful_model_training_flops_estimate"] != row["useful_linear_head_lora_ple_flops"] + row["algorithmic_attention_forward_and_backward_flops_estimate"]):
                    raise ValueError("Changing-batch row identity or useful work changed")
            timed, loop = rows[1:], rank["measured_loop_energy"]
            inputs, targets = sum(r["input_tokens"] for r in timed), sum(r["target_tokens"] for r in timed)
            work = sum(r["useful_model_training_flops_estimate"] for r in timed)
            scopes[str(index)] = {"input_tokens_per_second": inputs / loop["seconds"],
                "target_tokens_per_second": targets / loop["seconds"],
                "input_tokens_per_joule": inputs / loop["joules"] if loop["joules"] else None,
                "gpu_joules": loop["joules"], "estimated_useful_mfu_pct": 100 * work / loop["seconds"] / 1e12 / nominal[index],
                "useful_model_training_flops_estimate_total": work,
                "updates": [{"repetition": r["repetition"], "batch_index": r["batch_index"], "batch_sha256": r["batch_sha256"],
                    "input_tokens": r["input_tokens"], "target_tokens": r["target_tokens"],
                    "useful_model_training_flops_estimate": r["useful_model_training_flops_estimate"],
                    "input_tokens_per_second": r["input_tokens"] / r["step_seconds"]} for r in timed]}
        loop = result["measured_loop"]
        totals = schedule.totals(12)
        if (loop["input_tokens"] != totals["global_input_tokens"] or loop["target_tokens"] != totals["global_target_tokens"]
                or loop["useful_model_training_flops_estimate_total"] != sum(s["useful_model_training_flops_estimate_total"] for s in scopes.values())):
            raise ValueError("Changing-batch loop totals differ from actual scheduled work")
        for repetition, row in enumerate(result["aggregate"], 1):
            index = schedule.index(repetition)
            batch = schedule.batches[index]
            if (row["batch_index"] != index or row["batch_sha256"] != schedule.hashes[index]
                    or row["input_tokens"] != batch["global_input_tokens"] or row["target_tokens"] != batch["global_target_tokens"]
                    or row["useful_model_training_flops_estimate"] != sum(rank["rows"][repetition]["useful_model_training_flops_estimate"] for rank in result["per_rank"])):
                raise ValueError("Changing-batch aggregate does not match its per-GPU work")
        scopes["overall"] = {"input_tokens_per_second": loop["input_tokens_per_second"],
            "target_tokens_per_second": loop["target_tokens_per_second"], "input_tokens_per_joule": loop["input_tokens_per_joule"],
            "gpu_joules": loop["joules"], "estimated_useful_mfu_pct": loop["estimated_mfu_pct_of_nominal_dense_bf16"],
            "useful_model_training_flops_estimate_total": loop["useful_model_training_flops_estimate_total"],
            "updates": [{key: row[key] for key in ("repetition", "batch_index", "batch_sha256", "input_tokens", "target_tokens",
                "useful_model_training_flops_estimate", "input_tokens_per_second")} for row in result["aggregate"]]}
        status = "reference" if not comparison else "numerically qualified" if comparison["exact_loss_and_gradients"] else "provisional"
        records.append({"label": directory.name, "started_utc": receipt["started_utc"], "status": status,
            "cohort": fixture_sha, "protocol": "continuous",
            "configuration": {k: result[k] for k in ("softmax", "checkpoint_cache")}, "comparison": comparison,
            "scopes": scopes, "evidence_href": f"./{directory.name}/worker/result.json"})
        sources += [path, receipt_path, directory / "launch.json"]
        if comparison:
            sources.append(comparison_path)
        native_comparison_path = worker / "native-reference-comparison.json"
        if native_comparison_path.exists():
            records[-1]["native_reference_comparison"] = json.loads(native_comparison_path.read_text())
            sources.append(native_comparison_path)
        for name in ("sft.py", "varying_input.py", "window_attention.py", "window_vjp.cu", "window_softmax.cu", "selective_checkpointing.py", "compare.py"):
            source = directory / "code" / name
            if evidence(source)["sha256"] != receipt["source_sha256"][name]:
                raise ValueError("Changing-batch worker snapshot changed")
            sources.append(source)
        sources += [worker / f"rank{rank}.{kind}.safetensors" for rank in range(6) for kind in ("gradients", "training-state")]
    if not records:
        return None
    for receipt_path in OUTPUT.glob("e2b_six_varying*/receipt.json"):
        receipt = json.loads(receipt_path.read_text())
        if receipt["exit_code"] == 0:
            continue
        if "--repeats" not in receipt["command"] or receipt["command"][receipt["command"].index("--repeats") + 1] != "12":
            continue
        directory = receipt_path.parent
        log_path = directory / "log.txt"
        text = log_path.read_text()
        oom = "torch.OutOfMemoryError: CUDA out of memory" in text
        if (directory / "worker/result.json").exists():
            raise ValueError("Failed changing-batch launch unexpectedly retained a complete result")
        failures.append({"label": directory.name, "receipt_path": str(receipt_path),
            "exit_code": receipt["exit_code"], "timed_out": receipt["timed_out"], "log_path": str(log_path),
            "scope": "Changing-batch CUDA OOM before a completed warmup; no performance point" if oom and '"event": "step"' not in text else "Failed changing-batch launch; no performance point"})
        sources += [receipt_path, log_path, directory / "launch.json"]
        for name in ("sft.py", "varying_input.py", "selective_checkpointing.py"):
            source = directory / "code" / name
            if evidence(source)["sha256"] != receipt["source_sha256"][name]:
                raise ValueError("Failed changing-batch source snapshot changed")
            sources.append(source)
    sources += [fixture, fixture.with_name("sft_e2b_8k_varying_v1-report.json"), Path(__file__).with_name("references.json")]
    records.sort(key=lambda record: record["started_utc"])
    by_label = {record["label"]: record for record in records}
    for record in records:
        comparison = record["comparison"]
        if not comparison:
            record["native_reference_gate"] = "reference"
            record["exact_diagnostic"] = "reference"
            continue
        baseline = Path(comparison["baseline"]).parent.name
        failed = not comparison["exact_loss_and_gradients"] or baseline in by_label and by_label[baseline]["native_reference_gate"] not in ("reference", "exact")
        if record.get("native_reference_comparison"):
            failed |= not record["native_reference_comparison"]["exact_loss_and_gradients"]
        record["native_reference_gate"] = "failed" if failed else "exact" if baseline in by_label else "unverified"
        record["exact_diagnostic"] = "exact diagnostic" if record["native_reference_gate"] == "exact" else "exact diagnostic failed"
        if record["native_reference_gate"] != "exact":
            record["status"] = "provisional"
    annotate_qualification(records)
    return {"fixture_path": str(fixture), "fixture_sha256": fixture_sha, "scope": schedule.scope(12),
        "batch_count": 6, "unique_examples": 36, "updates_per_run": 12, "records": records, "failures": failures,
        "evidence": [evidence(source) for source in dict.fromkeys(sources)]}


def main():
    from plotly.offline import get_plotlyjs
    refs = json.loads(Path(__file__).with_name("references.json").read_text())
    hardware = json.loads((OLD / "patched615_pt/summary.json").read_text())["metrics"]
    runs = []
    for record in collect():
        if record["cohort"].get("model") != "e2b":
            continue
        directory = OUTPUT / record["label"]
        result = json.loads((directory / "result.json").read_text())
        timed_path = directory / "timed-counter-summary.json"
        counters = json.loads(timed_path.read_text()) if timed_path.exists() else None
        counter_rows = {row["uuid"]: row["metrics"] for row in counters["per_gpu"]} if counters else {}
        physical = [gpu["physical_gpu"] for gpu in record["per_gpu"]]
        tokens = sum(gpu["input_tokens"] for gpu in record["per_gpu"])
        cohort = hashlib.sha256(json.dumps(record["cohort"], sort_keys=True).encode()).hexdigest()
        useful = result.get("useful_model_training_flops_estimate")
        official_compute = sum(refs["gpus"][refs["installed"]["training_gpu_models"][i]]["dense_bf16_fp32_acc_tflops"] for i in physical)
        scopes = {}
        for gpu, rank in zip(record["per_gpu"], result["per_rank"]):
            index = gpu["physical_gpu"]
            rows = rank["rows"][1:]
            arithmetic = rank["arithmetic"]["useful_model_training_flops_estimate"]
            executed = rank["arithmetic"].get("executed_covered_matrix_flops") if result["attention"] == "eager" else None
            measured_compute = hardware[f"gpu{index}/bf16_gemm/8192_8192_8192"]["median_rate"] / 1e12
            nominal_compute = refs["gpus"][refs["installed"]["training_gpu_models"][index]]["dense_bf16_fp32_acc_tflops"]
            metrics = counter_rows.get(gpu["uuid"], {})
            loop = rank.get("measured_loop_energy")
            scopes[str(index)] = {"input_tokens_per_second": gpu["input_tokens"] / gpu["step_seconds"],
                "loop_average_input_tokens_per_second": gpu["input_tokens"] * len(rows) / loop["seconds"] if loop else None,
                "joules_per_input_token": gpu["joules_per_step"] / gpu["input_tokens"],
                "measured_mfu_pct": gpu["estimated_mfu_pct_of_measured_bf16"],
                "official_mfu_pct": median([100 * arithmetic / row["step_seconds"] / 1e12 /
                    refs["gpus"][refs["installed"]["training_gpu_models"][index]]["dense_bf16_fp32_acc_tflops"]
                    for row in rows]) if arithmetic else None,
                "power_watts": gpu["mean_gpu_board_watts"],
                "covered_measured_pct": median([100 * executed / row["step_seconds"] / 1e12 / measured_compute for row in rows]) if executed else None,
                "covered_official_pct": median([100 * executed / row["step_seconds"] / 1e12 / nominal_compute for row in rows]) if executed else None,
                "dram_read_pct": metrics.get("dram_read_pct", {}).get("mean"),
                "dram_write_pct": metrics.get("dram_write_pct", {}).get("mean"),
                "pcie_rx_pct": metrics.get("pcie_rx_pct", {}).get("mean"),
                "pcie_tx_pct": metrics.get("pcie_tx_pct", {}).get("mean"),
                "training_dram_gb_s": None, "phases": gpu["phase_seconds"],
                "peak_allocated_gib": gpu["peak_allocated_bytes"] / 2**30}
        executed_total = sum(rank["arithmetic"].get("executed_covered_matrix_flops", 0) for rank in result["per_rank"]) if result["attention"] == "eager" else None
        measured_total = hardware["six_gpu/bf16_gemm/8192_8192_8192"]["median_rate"] / 1e12 if len(physical) == 6 else sum(hardware[f"gpu{i}/bf16_gemm/8192_8192_8192"]["median_rate"] / 1e12 for i in physical)
        scopes["overall"] = {"input_tokens_per_second": record["loop_tokens_per_second"],
            "loop_average_input_tokens_per_second": result.get("measured_loop", {}).get("input_tokens_per_second"),
            "joules_per_input_token": record["joules_per_step"] / tokens,
            "measured_mfu_pct": record["measured_reference_mfu_pct"],
            "official_mfu_pct": median([100 * useful / row["step_seconds"] / 1e12 / official_compute
                                        for row in result["aggregate"]]) if useful else None,
            "covered_measured_pct": median([100 * executed_total / row["step_seconds"] / 1e12 / measured_total for row in result["aggregate"]]) if executed_total else None,
            "covered_official_pct": median([100 * executed_total / row["step_seconds"] / 1e12 / official_compute for row in result["aggregate"]]) if executed_total else None,
            "power_watts": median([sum(rank["rows"][rep]["energy"]["joules"] for rank in result["per_rank"]) /
                                    max(rank["rows"][rep]["energy"]["seconds"] for rank in result["per_rank"])
                                    for rep in range(1, len(result["aggregate"]) + 1)]),
            **{key: statistics.mean(scopes[str(i)][key] for i in physical)
               if all(scopes[str(i)][key] is not None for i in physical) else None
               for key in ("dram_read_pct", "dram_write_pct", "pcie_rx_pct", "pcie_tx_pct")},
            "training_dram_gb_s": None, "phases": record["phase_seconds"],
            "peak_allocated_gib": max(scopes[str(i)]["peak_allocated_gib"] for i in physical)}
        comparison = record.get("comparison")
        diagnostic = ("exact diagnostic" if comparison["exact_loss_and_gradients"] else
                  "tolerance diagnostic" if comparison["bf16_diagnostic_tolerance_pass"] else "exact diagnostic failed") if comparison else "reference"
        status = "numerically qualified" if diagnostic == "exact diagnostic" else "reference" if diagnostic == "reference" else "provisional"
        runs.append({"label": record["label"], "started_utc": record["started_utc"],
            "cohort": cohort, "context": "8k" if tokens > 20000 else "short", "physical_gpus": physical,
            "protocol": "continuous" if result.get("trajectory") else "reset",
            "measured_loop": result.get("measured_loop"),
            "status": status, "exact_diagnostic": diagnostic, "comparison": comparison, "scopes": scopes,
            "configuration": {**record["configuration"], "softmax": result.get("softmax", "torch")},
            "repeat_count": record["repeat_count"], "throughput_min": record["throughput_min"],
            "throughput_max": record["throughput_max"], "counter_scope": counters["scope"] if counters else None,
            "evidence": record["evidence"] + ([{"path": str(timed_path), "sha256": hashlib.sha256(timed_path.read_bytes()).hexdigest()}] if counters else [])})
    runs.sort(key=lambda r: r["started_utc"])
    annotate_qualification(runs)
    ceilings = []
    for index, model in enumerate(refs["installed"]["training_gpu_models"]):
        spec = refs["gpus"][model]
        ceilings.append({"gpu": index, "model": model,
            "official_bf16_tflops": spec["dense_bf16_fp32_acc_tflops"],
            "measured_bf16_tflops": hardware[f"gpu{index}/bf16_gemm/8192_8192_8192"]["median_rate"] / 1e12,
            "official_vram_gb_s": spec["vram_gb_s"],
            "measured_vram_gb_s": hardware[f"gpu{index}/vram_copy"]["median_rate"] / 1e9,
            "pcie_encoding_gb_s": refs["links"]["pcie4_x16"]["encoding_ceiling_gb_s_per_direction"],
            "measured_h2d_gb_s": hardware[f"gpu{index}/pinned_h2d"]["median_rate"] / 1e9,
            "official_board_watts": spec["reference_board_watts"], "installed_board_limit_watts": 600 if "5090" in model else 450})
    diagnostic = None
    candidates = [{"label": r["label"], "started_utc": r["started_utc"], "cohort": r["cohort"], "evidence": r["evidence"]} for r in runs]
    candidates += [{"label": r["label"], "started_utc": r["started_utc"], "cohort": r["cohort_sha256"], "evidence": r["evidence"]}
                   for r in diagnostic_runs() if r["model"] == "e2b"]
    diagnostics = sorted([r for r in candidates if (OUTPUT / r["label"] / "collective-wait-analysis.json").exists()], key=lambda r: r["started_utc"])
    if diagnostics:
        candidate = diagnostics[-1]
        path = OUTPUT / candidate["label"] / "collective-wait-analysis.json"
        report = json.loads(path.read_text())
        diagnostic = {"run": path.parent.name, "cohort": candidate["cohort"], "evidence": candidate["evidence"], "kernel_seconds": report["kernel_seconds"],
            "payload_mib": report["allreduce_bf16_payload_bytes"] / 2**20,
            "scope": report["scope"], "inference": report["inference"],
            "image": "data:image/png;base64," + base64.b64encode((path.parent / "collective-wait-preview.png").read_bytes()).decode(),
            "evidence_href": f"./{path.parent.name}/{path.name}"}
    attention_diagnostic = None
    attention_profiles = sorted([r for r in candidates if (OUTPUT / r["label"] / "attention-bottleneck-analysis.json").exists()], key=lambda r: r["started_utc"])
    if attention_profiles:
        candidate = attention_profiles[-1]
        path = OUTPUT / candidate["label"] / "attention-bottleneck-analysis.json"
        attention_diagnostic = {"run": candidate["label"], "cohort": candidate["cohort"],
            "report": json.loads(path.read_text()), "evidence": candidate["evidence"],
            "evidence_href": f"./{path.parent.name}/{path.name}"}
        note_path = path.with_name("attention-next-target.json")
        if note_path.exists():
            note = json.loads(note_path.read_text())
            for source in note["evidence"]:
                if evidence(Path(source["path"]))["sha256"] != source["sha256"]:
                    raise ValueError("Attention next-target evidence changed")
            attention_diagnostic["next_target_note"] = note
            attention_diagnostic["evidence"] = candidate["evidence"] + [evidence(note_path)] + note["evidence"]
    data = {"updated_utc": datetime.now(timezone.utc).isoformat(), "stage": "E2B SFT first", "diagnostic": diagnostic,
        "attention_diagnostic": attention_diagnostic,
        "memory_diagnostic": memory_diagnostic(candidates),
        "full_update_diagnostic": full_update_diagnostic(refs, hardware),
        "changing_batch_diagnostic": changing_batch_diagnostic(refs),
        "runs": runs, "ceilings": ceilings, "references": refs,
        "scope": "Fixed-batch rank-32 BF16 q/v LoRA diagnostics; reset and continuous-state protocols kept separate; numerical qualification is separate from unmeasured training quality",
        "metric_limits": {"dram_gb_s": "Unprofiled six-GPU SFT DRAM GB/s remains unmeasured. Actual local-component and single-GPU short-context full-update counter bytes are separately scoped; paired-control effective GB/s combines separate executions. DRAM activity is a separate proxy.",
            "covered_matrix": "Eager ATen matrix-shape estimate includes observed dense masked attention and checkpoint recomputation; excludes scalar work and is not hardware instruction counting. SDPA lacks full observer coverage and stays null.",
            "pcie": "Nsight sample percentage includes protocol bytes; overall is mean across the selected paths, not total payload throughput.",
            "power": "Cumulative board energy / covering interval; includes wait; excludes host/PSU.",
            "objective": "Raise correct tokens/s and tokens/J. Lower unnecessary traffic and waiting; resource saturation is not itself the objective."}}
    (OUTPUT / "progress.json").write_text(json.dumps(data, indent=2) + "\n")
    template = Path(__file__).with_name("progress.html").read_text()
    rendered = template.replace("__PLOTLY__", get_plotlyjs()).replace("__DATA__", json.dumps(data).replace("</", "<\\/"))
    (OUTPUT / "progress.html").write_text(rendered)
    print(OUTPUT / "progress.html")


if __name__ == "__main__":
    main()
