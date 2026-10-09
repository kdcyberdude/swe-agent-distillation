"""Export a compact scientific figure from the dashboard's real metrics."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "benchmarks/results/training_perf"


def main():
    data = json.loads((OUTPUT / "metrics.json").read_text())
    hardware = data["hardware_calibration"]["metrics"]
    figure, axes = plt.subplots(2, 3, figsize=(18, 9.4), constrained_layout=True)
    figure.suptitle("GPU hardware references and measured training", fontsize=23, weight="bold")
    x = np.arange(6)
    models = data["official"]["installed"]["training_gpu_models"]
    labels = [f"GPU{i}\n{m.removeprefix('RTX ')}" for i, m in enumerate(models)]
    for axis, suffix, scale, official, title in [
        (axes[0, 0], "vram_copy", 1e9, "vram_gb_s", "VRAM bandwidth (GB/s, read + write)"),
        (axes[0, 1], "bf16_gemm/8192_8192_8192", 1e12, "dense_bf16_fp32_acc_tflops", "Dense BF16 compute (TFLOP/s)"),
        (axes[0, 2], "pinned_h2d", 1e9, None, "CPU → GPU through PCIe risers (GB/s)")]:
        rated = [data["official"]["gpus"][m][official] if official else 31.50769230769231 for m in models]
        measured = [hardware[f"gpu{i}/{suffix}"]["median_rate"] / scale for i in range(6)]
        axis.bar(x - .18, rated, .35, label="Official / encoding limit", color="#ccd6e2")
        axis.bar(x + .18, measured, .35, label="Measured median, 3 repeats", color="#2673b8")
        for i, value in enumerate(measured):
            axis.text(i + .18, value * 1.015, f"{value:.1f}", ha="center", fontsize=9)
        axis.set_xticks(x, labels)
        axis.set_title(title, fontsize=13)
        axis.set_ylim(0, max(rated + measured) * 1.35)
        axis.legend(fontsize=8, loc="upper left")
    grpo = [r for r in data["runs"] if r["cohort"]["workload"] == "GRPO"]
    axis = axes[1, 0]
    axis.plot(range(len(grpo)), [r["loop_tokens_per_second"] for r in grpo], "o-", color="#2673b8", label="Update loop")
    axis.plot(range(len(grpo)), [r["charged_tokens_per_second"] for r in grpo], "o-", color="#d78031", label="Setup/update/export")
    axis.set_xticks(range(len(grpo)), ["Stock595", "Stock615", "Fork\ndefault", "Fork\nSYS", "P2P off\nreturn", "Fork\n8 streams"], fontsize=9)
    axis.set_title("31B GRPO update history (tokens/s)", fontsize=13)
    axis.legend(fontsize=8)
    axis.text(.03, .05, "Sequential observations; material host drift.\nRollout generation excluded.", transform=axis.transAxes, fontsize=9)
    axis = axes[1, 1]
    lookup = {r["label"]: r for r in data["runs"]}
    cards = ["4090", "5090", "six"]
    for offset, suffix, name, color in [(-.18, "gpu_v2_r3", "1–2k contexts / 9,581 tokens", "#2673b8"),
                                       (.18, "8k_r3", "7–8k contexts / 46,184 tokens", "#d78031")]:
        selected = [lookup[f"e2b_{card}_eager_{suffix}"] for card in cards]
        axis.bar(np.arange(3) + offset, [r["loop_tokens_per_second"] for r in selected], .35, label=name, color=color)
    axis.set_xticks(range(3), ["One 4090", "One 5090", "Six mixed GPUs"], fontsize=10)
    axis.set_title("E2B SFT eager: fixed batch within each context", fontsize=13)
    axis.legend(fontsize=8)
    axis = axes[1, 2]
    reference = next((r for r in data["runs"] if r["label"] == "sft31_cpu_baseline_r3"), None)
    if reference:
        for index, phase in enumerate(["forward_seconds", "backward_seconds", "gradient_validation_clip_seconds", "optimizer_seconds"]):
            bottom = [sum(r["phase_seconds"].get(p, 0) for p in ["forward_seconds", "backward_seconds", "gradient_validation_clip_seconds", "optimizer_seconds"][:index]) for r in reference["per_gpu"]]
            axis.bar(x, [r["phase_seconds"][phase] for r in reference["per_gpu"]], bottom=bottom, label=phase.replace("_seconds", "").replace("_", " "))
        axis.set_xticks(x, [f"GPU{i}" for i in range(6)])
        axis.legend(fontsize=8)
    axis.set_title("31B SFT per-GPU phase time (seconds)", fontsize=13)
    for axis in axes.flat:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=.18)
        axis.set_axisbelow(True)
    figure.text(.5, -.015, "No NVLink on these cards • SFT diagnostics do not qualify 32k • Useful FLOPs are estimates • Per-GPU energy, memory and timelines: dashboard.html", ha="center", fontsize=10)
    figure.savefig(OUTPUT / "overview.png", dpi=140, bbox_inches="tight")
    figure.savefig(OUTPUT / "overview.svg", bbox_inches="tight")
    print(OUTPUT / "overview.png")


if __name__ == "__main__":
    main()
