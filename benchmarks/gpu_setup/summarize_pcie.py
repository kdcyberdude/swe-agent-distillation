"""Compare measured host payload bandwidth with observed PCIe path limits."""
import argparse
import json
from pathlib import Path
import re


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("health", type=Path)
    parser.add_argument("--hardware", type=Path, required=True)
    parser.add_argument("--pci-capture", type=Path, required=True)
    args = parser.parse_args()
    health = json.loads((args.health / "result.json").read_text())
    hardware = json.loads((args.hardware / "summary.json").read_text())
    if health["source_sha256"]["compute.py"] != hardware["source_sha256"]["benchmarks/gpu_setup/compute.py"]:
        raise ValueError("Health and hardware calibration sources differ")
    if any(row["exit_code"] for row in health["receipts"]) or hardware["failures"]:
        raise ValueError("Successful hardware and health probes required")
    blocks = {block.split()[0]: block for block in args.pci_capture.read_text().split("\n\n") if block.strip()}
    rows = []
    for row, original in zip(health["summary"], health["before"]["gpus"]):
        gpu = row["gpu"]
        path = original["path"]
        host = path[-1]
        host_gt_s = float(host["max_link_speed"].split()[0])
        host_width = int(host["max_link_width"])
        host_cap = host_gt_s * host_width * (128 / 130 if host_gt_s >= 8 else 0.8) / 8
        active_gen, active_width = row["maximum_observed_generation"], row["maximum_observed_width"]
        gt_s = {1: 2.5, 2: 5, 3: 8, 4: 16, 5: 32}[active_gen]
        ceiling = gt_s * active_width * (128 / 130 if active_gen >= 3 else 0.8) / 8 if row["load_tested"] else None
        block = blocks.get(path[0]["pci"], "")
        status = next((line.strip() for line in block.splitlines() if "CESta:" in line), None)
        asserted = re.findall(r"(\w+)\+", status or "")
        record = {"gpu": gpu, "uuid": row["uuid"], "gpu_pci": path[0]["pci"], "root_port": host["pci"],
                  "host_advertised_max_gt_s": host_gt_s, "host_advertised_max_width": host_width,
                  "host_encoding_ceiling_gb_s": host_cap, "observed_load_generation": active_gen if row["load_tested"] else None,
                  "observed_load_width": active_width if row["load_tested"] else None,
                  "encoding_ceiling_gb_s": ceiling, "counter_deltas_nonzero": {k:v for k,v in row["error_counter_deltas"].items() if v},
                  "earlier_latched_correctable_flags": asserted, "cable_length_mm": None}
        for phase in ("pinned_h2d", "pinned_d2h"):
            metric = hardware["metrics"].get(f"gpu{gpu}/{phase}")
            record[phase + "_gb_s"] = metric["median_rate"] / 1e9 if metric else None
            record[phase + "_pct_encoding_ceiling"] = 100 * record[phase + "_gb_s"] / ceiling if metric and ceiling else None
        rows.append(record)
    aggregate_ceiling = sum(row["encoding_ceiling_gb_s"] for row in rows if row["encoding_ceiling_gb_s"])
    aggregate = {}
    for phase in ("pinned_h2d", "pinned_d2h"):
        metric = hardware["metrics"]["six_gpu/" + phase]
        aggregate[phase] = {"gb_s": metric["median_rate"] / 1e9,
                            "pct_sum_encoding_ceilings": 100 * metric["median_rate"] / 1e9 / aggregate_ceiling,
                            "pct_sum_isolated_measured": metric["concurrent_efficiency_vs_sum_isolated_pct"]}
    result = {"hardware": str(args.hardware.resolve()), "health": str(args.health.resolve()),
              "pci_capture": str(args.pci_capture.resolve()), "gpus": rows, "six_gpu": aggregate,
              "six_gpu_sum_encoding_ceilings_gb_s": aggregate_ceiling,
              "limitations": ["PCIe encoding ceilings precede packet, flow-control and platform overhead; they are not achievable payload targets",
                              "Payload measurements cover cable, GPU copy engine, root port and host memory together",
                              "Cable lengths are not yet mapped to GPU indices; do not infer a length effect from GPU model differences",
                              "Latched PCIe flags have unknown age; unchanged software counters do not certify signal integrity",
                              "Six-port encoding ceilings are sums of independent links, not a measured shared-host bandwidth ceiling",
                              "Gen5-capable GPU and motherboard specifications do not override the host's currently exposed Gen4 port limits"]}
    (args.health / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    lines = ["# PCIe and riser path baseline", "", "Measured payload comes from the three-repeat stock hardware suite. Health uses the same calibration source.", "",
             "| GPU | Root port | Active link | Encoding ceiling GB/s, one way | H2D GB/s (% ceiling) | D2H GB/s (% ceiling) | Earlier latched flags |",
             "|---|---|---|---:|---:|---:|---|"]
    for row in rows:
        active = f"Gen{row['observed_load_generation']} ×{row['observed_load_width']}" if row["observed_load_generation"] else "Not load-tested"
        ceiling = f"{row['encoding_ceiling_gb_s']:.2f}" if row["encoding_ceiling_gb_s"] else "—"
        def rate(phase):
            return f"{row[phase + '_gb_s']:.2f} ({row[phase + '_pct_encoding_ceiling']:.1f}%)" if row[phase + "_gb_s"] else "—"
        lines.append(f"| {row['gpu']} | {row['root_port']} | {active} | {ceiling} | {rate('pinned_h2d')} | {rate('pinned_d2h')} | {', '.join(row['earlier_latched_correctable_flags']) or 'None'} |")
    lines += ["", f"Sum of six Gen4 ×16 encoding ceilings: {aggregate_ceiling:.2f} GB/s per direction.", "",
              "| Six-GPU transfer | Payload GB/s | % sum link ceilings | % sum measured isolated |", "|---|---:|---:|---:|"]
    for phase, metric in aggregate.items():
        lines.append(f"| {phase} | {metric['gb_s']:.2f} | {metric['pct_sum_encoding_ceilings']:.1f}% | {metric['pct_sum_isolated_measured']:.1f}% |")
    changed = [row["gpu"] for row in rows if row["counter_deltas_nonzero"]]
    lines += ["", f"Software-visible counter increases during the health probe: {changed or 'none'}.", "",
              "GPU6 was observed only; its host port advertises Gen4 ×8 (15.75 GB/s encoding ceiling). "
              "The width is limited on the host side. ComfyUI was not interrupted.", "",
              "The six-GPU host-transfer loss relative to isolated transfers demonstrates a shared-path or concurrency limit. "
              "It does not identify the responsible host-memory, root-complex, scheduling or driver component. "
              "The earlier latched flags on GPUs2/4/6 warrant a controlled cable/slot comparison if reproducible; "
              "they cannot establish a cable-length penalty.", "", *[f"- {item}" for item in result["limitations"]], "",
              "The user reports one 5090 and two 4090s on 900 mm Lian Li cables; the remaining cards use 600 mm cables. "
              "Index mapping and exact SKU are unknown. Published [600 mm](https://lian-li.com/product/600mm-pci-e-4-0-riser-cable/) "
              "and [900 mm](https://lian-li.com/product/pw-pci-4-90/) models are rated PCIe4 ×16, 16 GT/s. "
              "[ASUS board specifications](https://www.asus.com/us/motherboards-components/motherboards/workstation/pro-ws-wrx90e-sage-se/techspec/) "
              "list six ×16 slots and one ×8 slot. This matches the observed lane-width pattern; physical slot numbers are not yet mapped.", ""]
    (args.health / "summary.md").write_text("\n".join(lines))
    print(f"Wrote {args.health / 'summary.md'}")


if __name__ == "__main__":
    main()
