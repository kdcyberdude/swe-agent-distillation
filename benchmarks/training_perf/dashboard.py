"""Build a standalone interactive dashboard from qualified, evidence-linked runs."""
from datetime import datetime
import hashlib
import html
import json
from pathlib import Path
import statistics

from energy import historical_energy
from telemetry_summary import measured_samples

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / "benchmarks/results/gpu_setup"
OUTPUT = ROOT / "benchmarks/results/training_perf"


def evidence(path):
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def collect():
    import sys
    sys.path.insert(0, str(ROOT / "benchmarks/gpu_setup"))
    from run import UUIDS
    records = []
    rollouts_path = ROOT / "grpo_workstation_lab/experiments/FRESHHEADPP1THREEFASTAPI5ITER5/prepared_rollouts.json"
    rollouts_sha256 = hashlib.sha256(rollouts_path.read_bytes()).hexdigest()
    segments = [s for r in json.loads(rollouts_path.read_text()) for s in r["segments"]]
    config = json.loads((ROOT / "models/gemma-4-31b-it-qat-w4a16-ct/config.json").read_text())["text_config"]
    for label in ["stock595_pt_current_v4", "stock615_pt_current", "patched615_pt_current",
                  "patched615_pt_current_sys_v2", "patched615_pt_current_sys_disabled_return",
                  "patched615_pt_current_eight_sys"]:
        directory = OLD / label
        summary = json.loads((directory / "summary.json").read_text())
        result = json.loads((directory / "result.json").read_text())
        start = datetime.fromisoformat(result["started_utc"]).timestamp()
        board = historical_energy(directory / "telemetry.csv", start,
                                  start + result["natural_terminal_seconds"], UUIDS)
        fingerprint = {"workload": "GRPO", "scope": "fixed CURRENT update/export (rollout generation excluded)",
            "model": "Gemma 4 31B QAT W4A16", "world_size": 6, "lora_rank": 32,
            "tokens": summary["tokens"], "actions": summary["actions"],
            "rollouts_sha256": summary["arithmetic"]["rollouts_sha256"],
            "numeric_checkpoint_config_sha256": summary["arithmetic"]["config_sha256"]}
        counters_path = directory / "hardware-metrics/summary.json"
        counters = json.loads(counters_path.read_text()) if counters_path.exists() else None
        counter_rows = {row["uuid"]: row for row in counters["per_gpu"]} if counters else {}
        per_gpu = [{"physical_gpu": r["physical_index"], "uuid": r["gpu_uuid"],
            "training_loop_seconds": r["backward_seconds"], "peak_allocator_bytes": r["allocator_peak_bytes"],
            "charged_gpu_joules_estimate": board["per_gpu"][r["gpu_uuid"]]["joules"],
            "energy_coverage_fraction": board["per_gpu"][r["gpu_uuid"]]["coverage_fraction"],
            "estimated_mfu_pct": None,
            "hardware_counter_window": counter_rows.get(r["gpu_uuid"]),
            "counter_scope": counters["scope"] if counters else None} for r in result["per_rank"]]
        if rollouts_sha256 != summary["arithmetic"]["rollouts_sha256"]:
            raise ValueError("Historical GRPO arithmetic inputs changed")
        reference = json.loads((Path(summary["hardware_reference"]) / "summary.json").read_text())["metrics"]
        for gpu in per_gpu:
            selected = segments[gpu["physical_gpu"]::6]
            tokens = sum(len(s["input_ids"]) for s in selected)
            actions = sum(sum(s["action_mask"]) for s in selected)
            attention = 0
            for segment in selected:
                length = len(segment["input_ids"])
                for kind in config["layer_types"]:
                    local = kind == "sliding_attention"
                    window = min(length, config["sliding_window"]) if local else length
                    pairs = window * (window + 1) // 2 + max(0, length - window) * window
                    attention += 12 * config["num_attention_heads"] * (config["head_dim"] if local else config["global_head_dim"]) * pairs
            useful = (summary["arithmetic"]["per_token_observed_graph_matrix_flops"] * tokens
                      + summary["arithmetic"]["per_action_selected_head_flops"] * actions + attention)
            gpu.update(input_tokens=tokens, actions=actions, useful_model_flops_estimate=useful,
                estimated_mfu_pct_of_measured_bf16=100 * useful / gpu["training_loop_seconds"] /
                    reference[f"gpu{gpu['physical_gpu']}/bf16_gemm/8192_8192_8192"]["median_rate"])
        if sum(g["useful_model_flops_estimate"] for g in per_gpu) != summary["arithmetic"]["model_training_flops_estimate"]:
            raise ValueError("Per-GPU GRPO arithmetic does not sum to the original qualified estimate")
        records.append({"label": label, "started_utc": result["started_utc"], "cohort": fingerprint,
            "configuration": summary.get("benchmark_configuration", {"NCCL_P2P_LEVEL": "default"}),
            "loop_tokens_per_second": summary["loop_tokens_per_second"],
            "charged_tokens_per_second": summary["tokens"] / summary["setup_update_export_seconds"],
            "measured_reference_mfu_pct": summary["estimated_loop_mfu_pct_of_measured_bf16_gemm"],
            "nominal_reference_mfu_pct": summary["estimated_loop_mfu_pct_of_nominal_dense_bf16"],
            "charged_seconds": summary["setup_update_export_seconds"], "energy": board,
            "charged_tokens_per_joule": summary["tokens"] / board["joules"] if board["joules"] else None,
            "quality_gate": result["all_six_preclip_gradients_exact_against_original_reference"],
            "repeat_count": 1, "uncertainty": "sequential runs; substantial host/thermal drift in controls; not an isolated causal driver estimate",
            "per_gpu": per_gpu,
            "evidence": [evidence(directory / p) for p in ["summary.json", "result.json", "inputs.json", "telemetry.csv"]]})
    for path in sorted(OUTPUT.glob("*/result.json")):
        result = json.loads(path.read_text())
        if result.get("workload") != "SFT":
            continue
        receipt = json.loads((path.parent / "receipt.json").read_text())
        if receipt["exit_code"]:
            continue
        if result.get("diagnostic_timing"):
            continue
        rows = result["aggregate"]
        hardware = json.loads((OLD / "patched615_pt/summary.json").read_text())["metrics"]
        counter_paths = sorted(path.parent.glob("hardware-metrics*/summary.json"))
        counter_data = json.loads(counter_paths[-1].read_text()) if counter_paths else None
        counter_rows = {r["uuid"]: r for r in counter_data["per_gpu"]} if counter_data else {}
        per_gpu = []
        for rank in result["per_rank"]:
            uuid = result["uuids"][rank["rank"]]
            physical = UUIDS.index(uuid)
            measured = hardware[f"gpu{physical}/bf16_gemm/8192_8192_8192"]["median_rate"]
            rr = rank["rows"][1:]
            useful = rank["arithmetic"]["useful_model_training_flops_estimate"]
            per_gpu.append({"physical_gpu": physical, "uuid": uuid,
                "step_seconds": statistics.median(r["step_seconds"] for r in rr),
                "setup_seconds": rank["setup_energy"]["seconds"],
                "setup_gpu_joules": rank["setup_energy"]["joules"],
                "input_tokens": rr[0]["input_tokens"], "target_tokens": rr[0]["target_tokens"],
                "joules_per_step": statistics.median(r["energy"]["joules"] for r in rr),
                "mean_gpu_board_watts": statistics.median(r["energy"]["mean_gpu_board_watts"] for r in rr),
                "peak_allocated_bytes": max(r["peak_allocated_bytes"] for r in rr),
                "peak_reserved_bytes": max(r["peak_reserved_bytes"] for r in rr),
                "hardware_counter_window": counter_rows.get(uuid),
                "counter_scope": counter_data["scope"] if counter_data else None,
                "phase_gpu_joules": {phase: statistics.median(
                    sum(p["joules"] for p in r["phase_energy"][phase]) for r in rr)
                    if all("phase_energy" in r for r in rr) and all(p["joules"] is not None for r in rr for p in r["phase_energy"][phase]) else None
                    for phase in ["forward", "backward"]},
                "telemetry": measured_samples(path.parent / "telemetry.csv", rank, uuid),
                "estimated_mfu_pct_of_measured_bf16": statistics.median(100 * useful / r["step_seconds"] / measured for r in rr) if useful else None,
                "phase_seconds": {key: statistics.median(r[key] for r in rr) for key in
                    ["forward_seconds", "backward_seconds", "gradient_validation_clip_seconds", "optimizer_seconds", "final_sync_wait_seconds"] if key in rr[0]},
                "raw_rank_report": str(path.parent / f"rank{rank['rank']}.json")})
        useful_total = result.get("useful_model_training_flops_estimate")
        measured_total = hardware["six_gpu/bf16_gemm/8192_8192_8192"]["median_rate"] if len(per_gpu) == 6 else sum(
            hardware[f"gpu{r['physical_gpu']}/bf16_gemm/8192_8192_8192"]["median_rate"] for r in per_gpu)
        records.append({"label": path.parent.name, "started_utc": result["started_utc"],
            "cohort": {k: result[k] for k in ["workload", "measurement_scope", "model", "precision", "world_size", "inputs_sha256", "lora_rank", "lora_alpha", "model_config_sha256", "uuids"]},
            "configuration": {k: result[k] for k in ["attention", "activation_storage", "torch", "source_sha256"]},
            "uuids": result["uuids"],
            "loop_tokens_per_second": statistics.median(r["input_tokens_per_second"] for r in rows),
            "target_tokens_per_second": statistics.median(r["target_tokens_per_second"] for r in rows),
            "throughput_min": min(r["input_tokens_per_second"] for r in rows),
            "throughput_max": max(r["input_tokens_per_second"] for r in rows),
            "joules_per_step": statistics.median(r["joules"] for r in rows) if all(r["joules"] is not None for r in rows) else None,
            "tokens_per_joule": statistics.median(r["input_tokens_per_joule"] for r in rows) if all(r["input_tokens_per_joule"] is not None for r in rows) else None,
            "measured_reference_mfu_pct": statistics.median(100 * useful_total / r["step_seconds"] / measured_total for r in rows) if useful_total else None,
            "repeat_count": len(rows), "quality_gate": result["quality"], "per_gpu": per_gpu,
            "measured_loop": result.get("measured_loop"),
            "phase_seconds": {key: statistics.median(max(rank["rows"][rep][key] for rank in result["per_rank"])
                            for rep in range(1, len(rows) + 1)) for key in
                            ["forward_seconds", "backward_seconds", "gradient_validation_clip_seconds", "optimizer_seconds"]},
            "telemetry_available": (path.parent / "telemetry.csv").exists(),
            "evidence": [evidence(path), evidence(path.parent / "receipt.json")] +
                ([evidence(path.parent / "telemetry.csv")] if (path.parent / "telemetry.csv").exists() else [])})
        comparison = path.parent / "comparison.json"
        records[-1]["configuration"]["assignment"] = result.get("assignment", "original")
        records[-1]["configuration"]["softmax"] = result.get("softmax", "torch")
        records[-1]["configuration"]["checkpoint_cache"] = result.get("checkpoint_cache", "none")
        records[-1]["configuration"]["trajectory"] = result.get("trajectory", False)
        if result.get("trajectory"):
            records[-1]["evidence"].extend(evidence(path.parent / f"rank{rank}.training-state.safetensors") for rank in range(result["world_size"]))
        records[-1]["evidence"].extend(evidence(p) for p in sorted(path.parent.glob("*-reference-comparison.json")))
        records[-1]["evidence"].extend(evidence(path.parent / name) for name in
            ("profile-summary.json", "collective-wait-analysis.json", "collective-wait-preview.png", "checkpoint-cache-analysis.json", "window-analysis.json") if (path.parent / name).exists())
        records[-1]["allocation_retry_warnings"] = (path.parent / "log.txt").read_text().count("memory allocation failed with OOM")
        if comparison.exists():
            records[-1]["comparison"] = json.loads(comparison.read_text())
            records[-1]["evidence"].append(evidence(comparison))
            records[-1]["candidate_status"] = "diagnostic tolerance passed; training quality unmeasured" if records[-1]["comparison"]["bf16_diagnostic_tolerance_pass"] else "PROVISIONAL: differs from native diagnostic; accuracy and training quality pending"
        else:
            records[-1]["candidate_status"] = "reference baseline; convergence not measured"
    for record in records:
        record["cohort_sha256"] = hashlib.sha256(json.dumps(record["cohort"], sort_keys=True).encode()).hexdigest()
    return records


def diagnostic_runs():
    records = []
    for path in sorted(OUTPUT.glob("*/result.json")):
        result = json.loads(path.read_text())
        if not result.get("diagnostic_timing"):
            continue
        receipt = json.loads((path.parent / "receipt.json").read_text())
        if receipt["exit_code"]:
            continue
        cohort = {k: result[k] for k in ["workload", "measurement_scope", "model", "precision", "world_size", "inputs_sha256", "lora_rank", "lora_alpha", "model_config_sha256", "uuids"]}
        records.append({"label": path.parent.name, "started_utc": result["started_utc"],
            "model": result["model"], "cohort_sha256": hashlib.sha256(json.dumps(cohort, sort_keys=True).encode()).hexdigest(),
            "profiled_repetition": result["profiled_repetition"],
            "reason": "A measured update was profiled; timing excluded from performance graphs",
            "evidence": [evidence(path.parent / name) for name in ("result.json", "receipt.json", "comparison.json",
                "profile-summary.json", "collective-wait-analysis.json", "collective-wait-preview.png", "attention-bottleneck-analysis.json") if (path.parent / name).exists()]})
    return records


def main():
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    OUTPUT.mkdir(parents=True, exist_ok=True)
    records = collect()
    references = json.loads(Path(__file__).with_name("references.json").read_text())
    calibration = json.loads((OLD / "patched615_pt/summary.json").read_text())
    peers = json.loads((OLD / "patched615_pt/communication.json").read_text())
    collectives = json.loads((OLD / "patched615_pt_nccl_sys_final/communication.json").read_text())
    payload = {"official": references, "hardware_calibration": calibration, "peer_links": peers,
               "six_gpu_collectives": collectives, "runs": records, "diagnostic_runs": diagnostic_runs(),
               "dashboard_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               "policy": "Compare matching cohort hashes. No speed or MFU is fabricated for unmeasured workloads. GPU energy is not whole-system energy."}
    (OUTPUT / "metrics.json").write_text(json.dumps(payload, indent=2) + "\n")
    plots, per_gpu_views = [], []
    hardware = make_subplots(rows=1, cols=3, subplot_titles=["VRAM: logical read + write GB/s", "Dense BF16 / FP32 accumulation TFLOP/s", "PCIe payload GB/s, one direction"])
    for col, suffix, scale, official_key in [(1, "vram_copy", 1e9, "vram_gb_s"),
        (2, "bf16_gemm/8192_8192_8192", 1e12, "dense_bf16_fp32_acc_tflops"),
        (3, "pinned_h2d", 1e9, None)]:
        labels, rates, caps, lower, upper = [], [], [], [], []
        for gpu, model in enumerate(references["installed"]["training_gpu_models"]):
            row = calibration["metrics"][f"gpu{gpu}/{suffix}"]
            labels.append(f"GPU{gpu} {model}")
            rates.append(row["median_rate"] / scale)
            caps.append(references["gpus"][model][official_key] if official_key else 31.50769230769231)
            lower.append((row["median_rate"] - row["min_rate"]) / scale)
            upper.append((row["max_rate"] - row["median_rate"]) / scale)
        hardware.add_trace(go.Bar(x=labels, y=caps, name="Official / encoding ceiling", marker_color="#ccd6e2", legendgroup="official", showlegend=col == 1), row=1, col=col)
        hardware.add_trace(go.Bar(x=labels, y=rates, name="Measured median, 3 repeats", legendgroup="measured", showlegend=col == 1,
            marker_color="#2673b8", error_y={"type": "data", "symmetric": False, "array": upper, "arrayminus": lower}), row=1, col=col)
    hardware.update_layout(height=470, barmode="group", template="plotly_white")
    plots.append(hardware)
    aggregate = make_subplots(rows=1, cols=4, subplot_titles=["BF16 TFLOP/s", "VRAM GB/s", "H2D GB/s", "D2H GB/s"])
    for col, (suffix, scale, name) in enumerate([("bf16_gemm/8192_8192_8192", 1e12, "BF16 TFLOP/s"), ("vram_copy", 1e9, "VRAM GB/s"),
                               ("pinned_h2d", 1e9, "H2D GB/s"), ("pinned_d2h", 1e9, "D2H GB/s")], 1):
        row = calibration["metrics"][f"six_gpu/{suffix}"]
        aggregate.add_trace(go.Bar(x=["Six GPUs"], y=[row["median_rate"] / scale], name=name, marker_color="#2673b8",
            customdata=[row["concurrent_efficiency_vs_sum_isolated_pct"]], hovertemplate=name + ": %{y:.2f}<br>%{customdata:.1f}% of summed isolated reference"), row=1, col=col)
    aggregate.update_layout(title="Six GPUs concurrently — separate axes for separate resources", height=350, template="plotly_white", showlegend=False)
    plots.append(aggregate)
    links = make_subplots(rows=1, cols=2, subplot_titles=["Direct GPU → GPU PCIe payload (GB/s)", "Six-GPU collectives, 64 MiB total (milliseconds)"])
    pairs = {"5090": "GPU0 ↔ GPU1 (5090 pair)", "4090": "GPU3 ↔ GPU4 (4090 pair)", "mixed": "GPU0 ↔ GPU3 (mixed)"}
    for direction in ["0_to_1", "1_to_0"]:
        links.add_trace(go.Bar(x=list(pairs.values()),
            y=[peers["peer_pairs"][name]["median_rates"]["enabled_write_unidirectional_gb_s/" + direction] for name in pairs],
            name="First → second" if direction == "0_to_1" else "Second → first"), row=1, col=1)
    links.add_hline(y=31.50769230769231, line_dash="dash", annotation_text="Gen4 x16 encoding ceiling", row=1, col=1)
    for control, label in [("disabled", "Host-backed SHM"), ("default", "SYS / P2P")]:
        links.add_trace(go.Bar(x=["all-reduce", "all-gather", "reduce-scatter"],
            y=[collectives["nccl"][f"{control}/{operation}/67108860"]["median_seconds"] * 1000
               for operation in ["all_reduce", "all_gather_into_tensor", "reduce_scatter_tensor"]], name=label), row=1, col=2)
    links.update_layout(height=400, template="plotly_white", barmode="group")
    plots.append(links)
    grpo = [r for r in records if r["cohort"]["workload"] == "GRPO"]
    history = make_subplots(rows=1, cols=2, subplot_titles=["GRPO update throughput — sequential observations", "Charged GPU energy efficiency (estimated)"])
    for metric, name in [("loop_tokens_per_second", "Training loop"), ("charged_tokens_per_second", "Setup + update + export")]:
        history.add_trace(go.Scatter(x=[r["label"] for r in grpo], y=[r[metric] for r in grpo], mode="lines+markers", name=name), row=1, col=1)
    history.add_trace(go.Bar(x=[r["label"] for r in grpo], y=[r["charged_tokens_per_joule"] for r in grpo], name="Tokens per GPU joule"), row=1, col=2)
    history.update_layout(height=570, template="plotly_white")
    plots.append(history)
    sft = [r for r in records if r["cohort"]["workload"] == "SFT"]
    if sft:
        groups = sorted({(r["cohort"]["model"], sum(g["input_tokens"] for g in r["per_gpu"]), r["configuration"]["trajectory"]) for r in sft})
        for model, tokens, trajectory in groups:
            selected = [r for r in sft if r["cohort"]["model"] == model and sum(g["input_tokens"] for g in r["per_gpu"]) == tokens and r["configuration"]["trajectory"] == trajectory]
            fig = make_subplots(rows=1, cols=2, subplot_titles=["Input tokens/s, repeat range", "Input tokens per GPU joule"])
            colors = ["#d39a3a" if r["candidate_status"].startswith("PROVISIONAL") else "#2673b8" for r in selected]
            fig.add_trace(go.Bar(x=[r["label"] for r in selected], y=[r["loop_tokens_per_second"] for r in selected], name="Input tokens/s", marker_color=colors,
                error_y={"type": "data", "symmetric": False,
                         "array": [r["throughput_max"] - r["loop_tokens_per_second"] for r in selected],
                         "arrayminus": [r["loop_tokens_per_second"] - r["throughput_min"] for r in selected]}), row=1, col=1)
            fig.add_trace(go.Bar(x=[r["label"] for r in selected], y=[r["tokens_per_joule"] for r in selected], name="Input tokens/J", marker_color=colors), row=1, col=2)
            protocol = "continuous AdamW" if trajectory else "reset repetitions"
            fig.update_layout(title=f"SFT {model}: {tokens:,} input tokens per global batch · {protocol} — amber candidates provisional", height=620, template="plotly_white", showlegend=False)
            plots.append(fig)
        for run in sft:
            run_plots = []
            per = make_subplots(rows=2, cols=2, subplot_titles=["Per-GPU phase seconds", "GPU energy / step (joules)", "Estimated MFU (% measured BF16)", "Peak allocated GPU memory (GiB)"])
            labels = [f"GPU{r['physical_gpu']}" for r in run["per_gpu"]]
            for phase in ["forward_seconds", "backward_seconds", "gradient_validation_clip_seconds", "optimizer_seconds", "final_sync_wait_seconds"]:
                per.add_trace(go.Bar(x=labels, y=[r["phase_seconds"].get(phase, 0) for r in run["per_gpu"]], name=phase.removesuffix("_seconds").replace("_", " ")), row=1, col=1)
            per.add_trace(go.Bar(x=labels, y=[r["joules_per_step"] for r in run["per_gpu"]], name="Board joules"), row=1, col=2)
            per.add_trace(go.Bar(x=labels, y=[r["estimated_mfu_pct_of_measured_bf16"] for r in run["per_gpu"]], name="Estimated MFU"), row=2, col=1)
            per.add_trace(go.Bar(x=labels, y=[r["peak_allocated_bytes"] / 2**30 for r in run["per_gpu"]], name="Peak allocated GiB"), row=2, col=2)
            per.update_layout(title=run["label"], height=650, barmode="stack", template="plotly_white")
            run_plots.append(per)
            if any(r["hardware_counter_window"] for r in run["per_gpu"]):
                activity = go.Figure()
                for key in ["sm_active_pct", "tensor_active_pct", "dram_read_pct", "dram_write_pct", "pcie_rx_pct", "pcie_tx_pct"]:
                    activity.add_trace(go.Bar(x=labels, y=[r["hardware_counter_window"]["metrics"][key]["mean"] if r["hardware_counter_window"] else None for r in run["per_gpu"]], name=key))
                activity.update_layout(title=run["label"] + " — sampled hardware activity, broader window than phases", height=380, template="plotly_white")
                run_plots.append(activity)
            if any(r["telemetry"]["samples"] for r in run["per_gpu"]):
                timeline = make_subplots(rows=2, cols=2, subplot_titles=["Board power samples (W)", "GPU busy samples (%) — distinct from MFU", "PCIe RX samples (NVML KB/s)", "PCIe TX samples (NVML KB/s)"])
                gpu_colors = ["#2673b8", "#d78031", "#2fa783", "#8561c5", "#d4546f", "#39a7bd"]
                for gpu in run["per_gpu"]:
                    samples = gpu["telemetry"]["samples"]
                    label = f"GPU{gpu['physical_gpu']}"
                    for row, col, key in [(1, 1, "board_power_watts"), (1, 2, "gpu_busy_pct"), (2, 1, "pcie_rx_nvml_kb_s"), (2, 2, "pcie_tx_nvml_kb_s")]:
                        timeline.add_trace(go.Scatter(x=[s["utc"] for s in samples], y=[s[key] for s in samples], mode="lines+markers", name=label, line_color=gpu_colors[gpu["physical_gpu"]], legendgroup=label, showlegend=(row, col) == (1, 1)), row=row, col=col)
                timeline.update_layout(title="Measured steps only; 200 ms sampling can miss short transfers", height=650, template="plotly_white")
                timeline.update_xaxes(title_text="UTC")
                run_plots.append(timeline)
            per_gpu_views.append((run, run_plots))
    latest = grpo[-1]
    per = make_subplots(rows=1, cols=3, subplot_titles=["GRPO: charged GPU energy estimate (joules)", "Hardware activity during observed window (%)", "Estimated MFU (% measured BF16)"])
    labels = [f"GPU{r['physical_gpu']}" for r in latest["per_gpu"]]
    per.add_trace(go.Bar(x=labels, y=[r["charged_gpu_joules_estimate"] for r in latest["per_gpu"]], name="Charged board joules"), row=1, col=1)
    for key in ["sm_active_pct", "tensor_active_pct", "dram_read_pct", "dram_write_pct", "pcie_rx_pct", "pcie_tx_pct"]:
        per.add_trace(go.Bar(x=labels, y=[r["hardware_counter_window"]["metrics"][key]["mean"] if r["hardware_counter_window"] else None for r in latest["per_gpu"]], name=key), row=1, col=2)
    per.add_trace(go.Bar(x=labels, y=[r["estimated_mfu_pct_of_measured_bf16"] for r in latest["per_gpu"]], name="Estimated useful MFU"), row=1, col=3)
    per.update_layout(title=latest["label"] + " — activity percentages are distinct from MFU", height=450, template="plotly_white")
    plots.append(per)
    table = "<tr><th>Run</th><th>Workload/model</th><th>Tokens/s</th><th>MFU % of measured BF16</th><th>Repeats</th><th>Status</th><th>Evidence</th></tr>"
    for r in records:
        mfu = r.get("measured_reference_mfu_pct")
        table += "<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in
            [r["label"], r["cohort"]["workload"] + "/" + r["cohort"]["model"], round(r["loop_tokens_per_second"], 2),
             round(mfu, 3) if mfu is not None else "not yet qualified", r["repeat_count"],
             r.get("candidate_status", "exact original gradient/state gates passed"), r["evidence"][0]["path"]]) + "</tr>"
    body = "".join(fig.to_html(full_html=False, include_plotlyjs=True if i == 0 else False) for i, fig in enumerate(plots))
    body += "<h2>Per-GPU SFT reports</h2><p>Open a run to inspect phase times, energy, useful MFU, memory and measured-step telemetry. Tensor/DRAM activity uses its recorded broader profiler window.</p>"
    for run, figures in per_gpu_views:
        body += "<details><summary>" + html.escape(run["label"] + " — " + run["candidate_status"]) + "</summary>"
        if run["allocation_retry_warnings"]:
            body += f"<p>{run['allocation_retry_warnings']} allocator retry warnings in the process log; the run completed. These are retained as memory-pressure evidence.</p>"
        body += "".join(fig.to_html(full_html=False, include_plotlyjs=False) for fig in figures) + "</details>"
    summary = "<h2>Current measured references</h2><table><tr><th>Workload</th><th>Input tokens/s</th><th>MFU % of measured BF16</th><th>GPU joules/step</th><th>Scope</th></tr>"
    for label, description, scope in [
        ("sft31_cpu_baseline_r3", "31B SFT / six GPUs", "Short fixed batch; CPU activation storage"),
        ("e2b_six_original_return_v3_r12", "E2B SFT / six GPUs", "Short fixed batch; 12 repeats; original assignment"),
        ("e2b_six_eager_8k_r3", "E2B SFT / six GPUs", "7–8k context fixed batch; 3 repeats"),
        ("patched615_pt_current_eight_sys", "31B GRPO / six GPUs", "Historical fixed CURRENT update/export; rollout generation excluded")]:
        run = next((r for r in records if r["label"] == label), None)
        if run:
            values = [description, f"{run['loop_tokens_per_second']:,.1f}", f"{run['measured_reference_mfu_pct']:.2f}",
                      f"{run['joules_per_step']:,.1f}" if run.get("joules_per_step") else "separate charged-window estimate", scope]
            summary += "<tr>" + "".join("<td>" + html.escape(value) + "</td>" for value in values) + "</tr>"
    summary += "</table><p>These are different objectives and context batches. SFT medians cover timed phases; setup, warmup and small instrumentation gaps are separate. MFU counts estimated useful work, excluding recomputation. Model convergence is unmeasured.</p>"
    document = """<!doctype html><html><head><meta charset="utf-8"><title>GPU training performance</title>
<style>body{font:16px system-ui;margin:32px;color:#182536;max-width:1600px}h1{font-size:30px}p{max-width:1050px;line-height:1.5}table{border-collapse:collapse;font-size:12px;width:100%}td,th{padding:9px;border-bottom:1px solid #ddd;text-align:left;overflow-wrap:anywhere}.note{padding:16px;background:#edf3fa;border-radius:10px}details{border:1px solid #ccd6e2;border-radius:8px;margin:12px 0;padding:14px}summary{cursor:pointer;font-weight:600}</style></head><body>
<h1>Hardware references and training progress</h1><p class="note">Three layers: official ratings → reproducible hardware calibration → measured training. PCIe risers are Gen4 paths; these cards have no NVLink. Reported PCIe bandwidth belongs to the entire path, not the cable alone. Boost can exceed nominal compute ratings. VRAM pools are independent.</p>
<p>Hover, zoom and toggle traces. Hardware error bars show the range of three repeats. Historical GRPO points exclude rollout generation and have substantial timing drift; their connecting line records history, not isolated causal gains. SFT points are separated by model and context batch. Amber bars are provisional candidates with differences from the native diagnostic. Floating-point differences alone do not establish incorrectness; numerical accuracy and training quality are assessed separately. Missing values mean unmeasured. GPU board energy excludes CPU, RAM and PSU losses.</p>""" + summary + body + "<h2>Evidence register</h2><table>" + table + "</table><p>Raw metrics, cohort hashes, provenance and energy coverage: metrics.json alongside this file. Comparisons require matching model, input tokens, precision, batch, objective and GPU UUID allocation.</p><script>document.querySelectorAll('details').forEach(d=>d.addEventListener('toggle',()=>{if(d.open)d.querySelectorAll('.plotly-graph-div').forEach(p=>Plotly.Plots.resize(p));}));</script></body></html>"
    (OUTPUT / "dashboard.html").write_text(document)
    print(OUTPUT / "dashboard.html")


if __name__ == "__main__":
    main()
