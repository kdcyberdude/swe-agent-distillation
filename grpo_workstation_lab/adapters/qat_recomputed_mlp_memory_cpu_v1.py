"""Repeat the pinned isolated CPU storage observer with nested MLP checkpoints."""

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import qat_chunked_mlp_backward_memory_cpu_v1 as previous
from qat_recomputed_mlp_policy_v1 import RecomputedMLP

ROOT = Path(__file__).resolve().parents[2]


def audit():
    import qat_chunked_activations_policy_v1 as chunks

    baseline_path = ROOT / "grpo_workstation_lab/experiments/QATCHUNKEDMLPBACKWARDMEMORYCPU1.json"
    baseline = json.loads(baseline_path.read_text())
    for rel, digest in baseline["source_sha256"].items():
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == digest, rel
    original = chunks.ChunkedMLP
    with patch.object(chunks, "ChunkedMLP", RecomputedMLP):
        result = previous.audit()
    assert chunks.ChunkedMLP is original
    result["status"] = "cpu_nested_mlp_checkpoint_comparison_no_gpu"
    result["baseline"] = str(baseline_path.relative_to(ROOT))
    for path in (Path(__file__), Path(__file__).with_name("qat_recomputed_mlp_policy_v1.py"), baseline_path):
        result["source_sha256"][str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    result["comparison"] = []
    for old, new in zip(baseline["witnesses"], result["witnesses"]):
        assert all(old[k] == new[k] for k in ("length", "chunk", "mode"))
        peaks = lambda w: max(e["live_noninput_nonparameter_bytes"]
            for e in w["peak_events"].values() if e is not None)
        if old["mode"] != "no_grad":
            assert peaks(new) < peaks(old)
        result["comparison"].append({"length": old["length"], "chunk": old["chunk"], "mode": old["mode"],
            "prior_peak_bytes": peaks(old), "nested_checkpoint_peak_bytes": peaks(new)})
    result["limitations"].append("Only the isolated observer construction is patched to the new class; the original module binding is restored. This does not select a production/GPU factory.")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    report = audit()
    path = ROOT / "grpo_workstation_lab/experiments/QATRECOMPUTEDMLPMEMORYCPU1.json"
    if args.write:
        with path.open("x") as stream:
            json.dump(report, stream, indent=2, sort_keys=True)
            stream.write("\n")
    print(json.dumps({"path": str(path) if args.write else None, "comparison": report["comparison"]}))
