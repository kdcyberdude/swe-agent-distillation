"""Summarize saved peer matrices and correctness-checked NCCL controls."""
import argparse
import json
from pathlib import Path
import re
import statistics


def matrix(text, heading, kind="float"):
    tail = text.split(heading, 1)[1]
    found = re.findall(r"^\s*([01])\s+([\d.]+)\s+([\d.]+)\s*$", tail, re.M)[:2]
    if [row[0] for row in found] != ["0", "1"]:
        raise ValueError(f"Missing peer matrix: {heading}")
    convert = int if kind == "int" else float
    return [[convert(row[1]), convert(row[2])] for row in found]


def summarize(directory):
    run = json.loads((directory / "run.json").read_text())
    peers, nccl = {}, {}
    checks = 0
    for path in sorted(directory.glob("*_p2pBandwidthLatencyTest_r*.log")):
        label = path.name.split("_")[0]
        text = path.read_text()
        connectivity = matrix(text, "P2P Connectivity Matrix", "int")
        info = peers.setdefault(label, {"direct_peer_access_each_run": [], "rates": {}})
        info["direct_peer_access_each_run"].append([connectivity[0][1], connectivity[1][0]])
        for name, heading in {
            "fallback_unidirectional_gb_s": "Unidirectional P2P=Disabled Bandwidth Matrix",
            "enabled_write_unidirectional_gb_s": "Unidirectional P2P=Enabled Bandwidth (P2P Writes) Matrix",
            "enabled_read_unidirectional_gb_s": "Unidirectional P2P=Enabled Bandwidth (P2P Reads) Matrix",
            "enabled_bidirectional_gb_s": "Bidirectional P2P=Enabled Bandwidth Matrix",
            "enabled_write_gpu_latency_us": "P2P=Enabled Latency (P2P Writes) Matrix",
        }.items():
            values = matrix(text, heading)
            for direction, value in [("0_to_1", values[0][1]), ("1_to_0", values[1][0])]:
                info["rates"].setdefault(name + "/" + direction, []).append(value)
    for path in sorted(directory.glob("nccl_*_r*.log")):
        text = path.read_text()
        payloads = [json.loads(line) for line in text.splitlines() if line.startswith('{"kind": "p2p_driver_isolated_NCCL')]
        if len(payloads) != 1 or payloads[0]["status"] != "synthetic_control_pass":
            raise ValueError(f"Missing successful NCCL payload: {path}")
        result = payloads[0]
        ranks = result["per_rank"]
        arm = result["p2p_control"]
        for index, row in enumerate(ranks[0]["rows"]):
            key = f"{arm}/{row['operation']}/{row['actual_global_buffer_bytes']}"
            info = nccl.setdefault(key, {"seconds": [], "transport_labels": [],
                                         "operation": row["operation"], "global_bytes": row["actual_global_buffer_bytes"]})
            times = [max(rank["rows"][index]["timings_seconds"][sample] for rank in ranks) for sample in range(5)]
            info["seconds"].append(statistics.median(times))
            info["transport_labels"] = sorted(set(info["transport_labels"]) | set(re.findall(r" via ([A-Za-z0-9_/]+)", text)))
            checks += sum(rank["rows"][index]["integer_exact_BF16_pattern_passes"] for rank in ranks)
            if any(rank["rows"][index]["integer_exact_BF16_pattern_passes"] != 7 for rank in ranks):
                raise ValueError("Incomplete NCCL correctness repetitions")
    for info in peers.values():
        info["median_rates"] = {key: statistics.median(values) for key, values in info["rates"].items()}
    for info in nccl.values():
        info["median_seconds"] = statistics.median(info["seconds"])
        info["min_seconds"], info["max_seconds"] = min(info["seconds"]), max(info["seconds"])
        info["algorithm_bandwidth_gb_s"] = info["global_bytes"] / info["median_seconds"] / 1e9
        factor = (2 if info["operation"] == "all_reduce" else 1) * 5 / 6
        info["normalized_bus_bandwidth_gb_s"] = info["algorithm_bandwidth_gb_s"] * factor
    result = {"source_sha256": run["source_sha256"], "peer_pairs": peers, "nccl": nccl,
              "integer_exact_nccl_checks": checks,
              "notes": ["Enabled CUDA-sample labels still mean host fallback when peer access is zero.",
                        "Peer matrices are capability controls, not definitive hardware ceilings; self-copy diagonals are excluded.",
                        "NCCL times use the slowest rank for each synchronized repetition, then medians across runs.",
                        "Normalized bus bandwidth is an NCCL traffic convention, not measured physical PCIe traffic."]}
    (directory / "communication.json").write_text(json.dumps(result, indent=2) + "\n")
    lines = ["# GPU communication baseline", "", f"{checks:,} integer-exact NCCL checks passed.", "",
             "| Pair | Direct access in both directions, each run | Enabled write GB/s, both directions | Bidirectional GB/s | GPU latency µs |",
             "|---|---|---:|---:|---:|"]
    for pair, info in peers.items():
        values = info["median_rates"]
        def both(key):
            return " / ".join(f"{values[key + '/' + direction]:.2f}" for direction in ("0_to_1", "1_to_0"))
        lines.append(f"| {pair} | {info['direct_peer_access_each_run']} | {both('enabled_write_unidirectional_gb_s')} | {both('enabled_bidirectional_gb_s')} | {both('enabled_write_gpu_latency_us')} |")
    lines += ["", "| NCCL arm / operation / global bytes | Median ms | Algorithm GB/s | Normalized bus GB/s | Transport labels |",
              "|---|---:|---:|---:|---|"]
    for key, info in nccl.items():
        lines.append(f"| {key} | {1000 * info['median_seconds']:.4f} | {info['algorithm_bandwidth_gb_s']:.3f} | {info['normalized_bus_bandwidth_gb_s']:.3f} | {', '.join(info['transport_labels'])} |")
    lines += ["", *[f"- {note}" for note in result["notes"]], ""]
    (directory / "communication.md").write_text("\n".join(lines))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--before", type=Path)
    args = parser.parse_args()
    after = summarize(args.run.resolve())
    if args.before:
        before = summarize(args.before.resolve())
        if before["source_sha256"] != after["source_sha256"]:
            raise ValueError("Communication benchmark sources differ")
        compared = {key: {"before_seconds": before["nccl"][key]["median_seconds"],
                          "after_seconds": info["median_seconds"],
                          "speedup": before["nccl"][key]["median_seconds"] / info["median_seconds"]}
                    for key, info in after["nccl"].items()}
        (args.run / "communication_comparison.json").write_text(json.dumps(compared, indent=2) + "\n")
    print(f"Wrote {args.run / 'communication.md'}")


if __name__ == "__main__":
    main()
