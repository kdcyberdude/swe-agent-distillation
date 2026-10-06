"""Preserve v1 traces while correcting its count of q-norm statistic tensors."""

import argparse
import hashlib
import json
from pathlib import Path

import qat_chunked_qv_memory_cpu_v1 as previous
from qat_chunked_qv_policy_v1 import TOKEN_CHUNK


def audit():
    report = previous.audit()
    witness = report["observations"]["original_q_norm"]
    _, length, heads, dim = witness["input_shape"]
    # The recorded mul peak holds two FP32 vectors and two FP32 statistic tensors.
    assert witness["peak_event"]["live_transient_bytes"] == 8 * length * heads * dim + 8 * length * heads
    real = report["real_meta_configuration"]
    out_features, head_dim = real["global_q_out_features"], real["global_head_dim"]
    for row in report["conditional_phase_bounds"]:
        length = row["sequence_length"]
        heads = out_features // head_dim
        row["original_q_norm_transient_estimate_bytes"] = 8 * length * out_features + 8 * length * heads
        corrected = max(4 * length * out_features,
            (2 * length + 6 * TOKEN_CHUNK) * out_features + 8 * TOKEN_CHUNK * heads + 4 * head_dim)
        assert corrected == row["q_norm_transient_bytes"]  # cat remains the maximum at both target lengths
    report["schema_version"] = 2
    report["source_sha256"][str(Path(__file__).relative_to(previous.ROOT))] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    report["v1_correction"] = "The initial original-q-norm estimate counted one FP32 statistic tensor; its captured peak has two. Corrected original estimates add 4*length*heads bytes. Chunked cat maxima and all new phase bounds are unchanged. Preserve QATCHUNKEDQVMEMORYCPU1 as the initial raw record."
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    report = audit()
    path = previous.ROOT / "grpo_workstation_lab/experiments/QATCHUNKEDQVMEMORYCPU2.json"
    if args.write:
        with path.open("x") as stream:
            json.dump(report, stream, indent=2, sort_keys=True)
            stream.write("\n")
    print(json.dumps({"path": str(path) if args.write else None,
        "peaks": {k: r["peak_event"]["live_transient_bytes"] for k, r in report["observations"].items()},
        "correction": report["v1_correction"]}, indent=2))


if __name__ == "__main__":
    main()
