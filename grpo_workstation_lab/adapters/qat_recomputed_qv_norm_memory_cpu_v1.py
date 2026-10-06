"""Pinned CPU q/v/norm observer with new nested checkpoint construction classes."""

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import qat_qv_norm_backward_memory_cpu_v1 as previous
from qat_recomputed_qv_norm_policy_v1 import RecomputedLoRA, RecomputedQNorm

ROOT = Path(__file__).resolve().parents[2]


def audit():
    import qat_chunked_qv_policy_v1 as chunks

    baseline_path = ROOT / "grpo_workstation_lab/experiments/QATQVNORMBACKWARDMEMORYCPU1.json"
    baseline = json.loads(baseline_path.read_text())
    for rel, digest in baseline["source_sha256"].items():
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == digest, rel
    original_lora, original_norm = chunks.ChunkedLoRA, chunks.ChunkedQNorm
    with patch.object(chunks, "ChunkedLoRA", RecomputedLoRA), patch.object(chunks, "ChunkedQNorm", RecomputedQNorm):
        result = previous.audit()
    assert chunks.ChunkedLoRA is original_lora and chunks.ChunkedQNorm is original_norm
    result["status"] = "cpu_nested_qv_qnorm_checkpoint_comparison_no_gpu"
    result["baseline"] = str(baseline_path.relative_to(ROOT))
    for path in (Path(__file__), Path(__file__).with_name("qat_recomputed_qv_norm_policy_v1.py"), baseline_path):
        result["source_sha256"][str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    result["comparison"] = []
    for old, new in zip(baseline["witnesses"], result["witnesses"]):
        assert all(old[k] == new[k] for k in ("primitive", "length", "chunk", "mode"))
        peaks = lambda w: max(e["live_noninput_nonparameter_bytes"]
            for e in w["peak_events"].values() if e is not None)
        if old["mode"] != "no_grad":
            assert peaks(new) < peaks(old)
        else:
            assert peaks(new) == peaks(old)
        result["comparison"].append({"primitive": old["primitive"], "length": old["length"], "mode": old["mode"],
            "prior_peak_bytes": peaks(old), "nested_checkpoint_peak_bytes": peaks(new)})
    result["limitations"].append("Construction-class bindings are temporary in the isolated observer and restored; no production/GPU factory is selected.")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    report = audit()
    path = ROOT / "grpo_workstation_lab/experiments/QATRECOMPUTEDQVNORMMEMORYCPU1.json"
    if args.write:
        with path.open("x") as stream:
            json.dump(report, stream, indent=2, sort_keys=True)
            stream.write("\n")
    print(json.dumps({"path": str(path) if args.write else None, "comparison": report["comparison"]}))
