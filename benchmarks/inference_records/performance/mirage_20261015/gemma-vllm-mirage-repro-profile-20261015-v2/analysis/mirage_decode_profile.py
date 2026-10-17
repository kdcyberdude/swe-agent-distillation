from collections import defaultdict
import gzip
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path.cwd() / "benchmarks/training_perf"))
from inference_profile import intervals_summary

root = Path(sys.argv[1])
reports = []
for phase in ("stock_before", "mirage"):
    for gpu in (0, 2):
        paths = list((root / phase / f"gpu{gpu}/traces").glob("*.json.gz"))
        if not paths:
            continue
        with gzip.open(paths[0], "rt") as file:
            events = json.load(file)["traceEvents"]
        kernels = [e for e in events if e.get("ph") == "X" and e.get("cat") == "kernel"]
        samplers = sorted((e for e in kernels if e["name"] == "_gumbel_sample_kernel"), key=lambda e: e["ts"])
        if len(samplers) != 16:
            raise ValueError(f"Expected16 sampled tokens, got{len(samplers)}: {paths[0]}")
        start = samplers[0]["ts"] + samplers[0]["dur"]
        selected = [e for e in events if e.get("ph") == "X"
                    and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")
                    and e.get("dur", 0) > 0 and e["ts"] >= start]
        operations = defaultdict(list)
        for event in selected:
            operations[event["cat"], event["name"]].append(event["dur"])
        timing = intervals_summary([(e["ts"], e["ts"] + e["dur"]) for e in selected])
        gaps = timing.pop("gaps_us")
        timing["gap_sum_us"] = sum(gaps)
        rows = [{"category": k[0], "name": k[1], "count": len(v),
                 "sum_us": sum(v), "median_us": statistics.median(v)} for k, v in operations.items()]
        reports.append({"phase": phase, "physical_gpu": gpu, "trace": str(paths[0]),
                        "timing": timing, "operations": sorted(rows, key=lambda r: -r["sum_us"]),
                        "scope": "After first GPU sampler:15decode steps plus bookkeeping, instrumented. "
                                 "No claim of uninstrumented speed or useful MFU."})
output = Path(sys.argv[2])
output.write_text(json.dumps(reports, indent=2) + "\n")
for report in reports:
    print(report["phase"], report["physical_gpu"], report["timing"])
    for row in report["operations"][:8]:
        print(row["count"], round(row["sum_us"], 1), round(row["median_us"], 3), row["name"][:170])
