"""Bounded SYS/P2P protocol comparison using the unchanged collective worker."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess

from run import ROOT, UUIDS, PYTHON, REPORTS, case, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True)
    args = parser.parse_args()
    if not args.label.replace("_", "").replace("-", "").isalnum():
        parser.error("Use a simple create-only label")
    worker = REPORTS / "p2p_driver_isolated_NCCL_control_worker_v1.py"
    output = ROOT / "benchmarks/results/gpu_setup" / args.label
    with (output.parent / "benchmark.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        owners = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid",
                                          "--format=csv,noheader"], text=True)
        if any(uuid in owners for uuid in UUIDS):
            raise RuntimeError("Selected GPU has another compute owner")
        output.mkdir(exist_ok=False)
        subprocess.run(["/usr/bin/python3", str(Path(__file__).with_name("verify_arm.py")),
                        "--arm", "patched615", "--passthrough", "--output", str(output / "arm.json")],
                       check=True)
        env = {k: v for k, v in os.environ.items() if not k.startswith("NCCL_")}
        env.update(CUDA_VISIBLE_DEVICES=",".join(UUIDS), CUDA_DEVICE_ORDER="PCI_BUS_ID",
                   OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", CUBLAS_WORKSPACE_CONFIG=":4096:8",
                   PYTHONDONTWRITEBYTECODE="1", NCCL_P2P_LEVEL="SYS", NCCL_DEBUG="INFO",
                   NCCL_DEBUG_SUBSYS="INIT,GRAPH,P2P,SHM,TUNING")
        record = {"scope": "Synthetic SYS/P2P protocol diagnostic; no training or global settings",
                  "started_utc": datetime.now(timezone.utc).isoformat(), "repeats": 3,
                  "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                  "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                    for p in (worker, Path(__file__))}, "cases": [], "status": "running"}
        write(output / "run.json", record)
        measurements = {}
        checks = 0
        for repeat in range(3):
            for protocol in (("auto", "simple") if repeat % 2 == 0 else ("simple", "auto")):
                child = dict(env)
                if protocol == "simple":
                    child["NCCL_PROTO"] = "Simple"
                name = f"nccl_{protocol}_r{repeat}"
                child["NCCL_TOPO_DUMP_FILE"] = str(output / (name + "-topology.xml"))
                result = case(output, name,
                    [str(PYTHON), "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=6",
                     "--max-restarts=0", str(worker), "--execute", "--expected-uuids", ",".join(UUIDS),
                     "--p2p-control", "default"], child, 90)
                record["cases"].append(result)
                write(output / "run.json", record)
                if result["exit_code"]:
                    raise RuntimeError("Protocol probe failed: " + name)
                text = (output / (name + ".log")).read_text()
                payloads = [json.loads(line) for line in text.splitlines()
                            if line.startswith('{"kind": "p2p_driver_isolated_NCCL')]
                if len(payloads) != 1 or payloads[0]["status"] != "synthetic_control_pass":
                    raise ValueError("One successful unchanged worker payload required")
                links = re.findall(r"Channel \d+/\d+ : (\d+)\[\d+\] -> (\d+)\[\d+\] via (\S+)", text)
                if (not links or any(link[2] != "P2P/CUMEM" for link in links)
                        or {int(link[0]) for link in links} != set(range(6))
                        or {int(link[1]) for link in links} != set(range(6))):
                    raise ValueError("All six ranks require logged peer links without host fallback")
                result["selected_peer_link_count"] = len(links)
                ranks = payloads[0]["per_rank"]
                if len(ranks) != 6 or [r["uuid"] for r in ranks] != UUIDS:
                    raise ValueError("Rank/device selection changed")
                for index, row in enumerate(ranks[0]["rows"]):
                    values = [r["rows"][index] for r in ranks]
                    if any(v["integer_exact_BF16_pattern_passes"] != 7 for v in values):
                        raise ValueError("Incomplete collective correctness checks")
                    checks += sum(v["integer_exact_BF16_pattern_passes"] for v in values)
                    key = f"{row['operation']}/{row['actual_global_buffer_bytes']}"
                    times = [max(v["timings_seconds"][i] for v in values) for i in range(5)]
                    measurements.setdefault(key, {}).setdefault(protocol, []).append(statistics.median(times))
        comparison = {}
        for key, values in measurements.items():
            auto, simple = (statistics.median(values[name]) for name in ("auto", "simple"))
            comparison[key] = {"run_medians_seconds": values, "auto_median_seconds": auto,
                               "simple_median_seconds": simple, "simple_speedup": auto / simple}
        if checks != 3024 or len(comparison) != 12:
            raise ValueError("Incomplete six-case protocol matrix")
        record.update(status="complete", finished_utc=datetime.now(timezone.utc).isoformat(),
                      integer_exact_checks=checks, comparison=comparison,
                      limitation="Three alternating synthetic repetitions per protocol. Integer-exact checks do not qualify training floating-point reductions. No forced protocol is installed globally.")
        write(output / "run.json", record)
        print(json.dumps(comparison, indent=2), flush=True)


if __name__ == "__main__":
    main()
