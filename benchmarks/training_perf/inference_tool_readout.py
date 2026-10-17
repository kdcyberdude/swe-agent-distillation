"""Audit replay receipts and compare cold versus warm request latency honestly."""
import argparse
import json
from pathlib import Path
import statistics

from inference_bench import sha, write


def readout(job):
    receipt = json.loads((job / "receipt.json").read_text())
    if receipt["exit_code"] != 0:
        raise ValueError("A failed replay is partial evidence, not a completed benchmark")
    output = job / "worker"
    completion = json.loads((output / "completion.json").read_text())
    if not completion["completed"] or completion["requests"] != 54:
        raise ValueError("Missing replay completion")
    fleet = json.loads((output / "fleet.json").read_text())
    if len(fleet) != 9 or {(r["policy"], r["turn"]) for r in fleet} != {
            (p, t) for p in ("cold_before", "warm", "cold_after") for t in range(3)}:
        raise ValueError("Every cache policy and tool turn must be present exactly once")
    summary = {}
    for policy in ("cold_before", "warm", "cold_after"):
        rows = [r for r in fleet if r["policy"] == policy]
        summary[policy] = dict(fleet_generation_seconds=sum(r["fleet_wall_seconds"] for r in rows),
            prompt_tokens=sum(r["prompt_tokens"] for r in rows),
            cached_tokens=sum(r["cached_tokens"] for r in rows),
            generated_tokens=sum(r["generated_tokens"] for r in rows),
            preemptions=sum(r["preemptions"] for r in rows),
            output_limited=sum(r["output_limited"] for r in rows),
            turn_median_ttft_seconds=[statistics.median(r["ttft_seconds"]) for r in rows])
    per_turn = []
    for turn in range(3):
        rows = {r["policy"]: r for r in fleet if r["turn"] == turn}
        if len({r["prompt_tokens"] for r in rows.values()}) != 1:
            raise ValueError("Cold and warm must replay identical prompt work")
        warm = rows["warm"]
        per_turn.append(dict(turn=turn, prompt_tokens=warm["prompt_tokens"],
            warm_cached_fraction=warm["cached_tokens"] / warm["prompt_tokens"],
            cold_before_median_ttft=statistics.median(rows["cold_before"]["ttft_seconds"]),
            warm_median_ttft=statistics.median(warm["ttft_seconds"]),
            cold_after_median_ttft=statistics.median(rows["cold_after"]["ttft_seconds"])))
    diagnostics = {}
    for directory in sorted(output.glob("engine[0-9]*")):
        if not directory.is_dir():
            continue
        rows = json.loads((directory / "diagnostics.json").read_text())
        diagnostics[directory.name] = {policy: dict(
            identical=sum(p["token_ids_identical"] for r in rows if r["policy"] == policy for p in r["pairs"]),
            total=sum(len(r["pairs"]) for r in rows if r["policy"] == policy))
            for policy in ("warm", "cold_after")}
    return dict(job=str(job), receipt_sha256=sha(job / "receipt.json"), model=completion["model"],
        summaries=summary, turns=per_turn, exact_output_diagnostics=diagnostics, promoted=False,
        scope="Natural-EOS actor-history replay. Different outputs mean different generated work; "
              "wall latency is measured but is not an equal-work throughput speedup. "
              "No live tool execution, task-success or universal-quality claim. "
              "Native APC benefit cannot be credited to Mirage.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write(args.output, readout(args.job))
