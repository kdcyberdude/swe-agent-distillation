"""Read frozen controls and checkpoint headers only; never load tensor values."""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import struct
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "openscience_workstation_lab"
SITE = ROOT / "benchmarks/.venv/lib/python3.12/site-packages/vllm"
COHORT_SHA = "799fdb572502a548e08a87d7415342b51588f07a3fc646c26da345cf719315e9"
GIB = 1024**3


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def audit():
    cohort_path = LAB / "cohorts_v1.json"
    if sha(cohort_path) != COHORT_SHA:
        raise ValueError("frozen cohort changed")
    cohort = read(cohort_path)
    canonical = read(ROOT / "benchmarks/task_ids.json")
    controls = []
    for task in cohort["stage_one_24"]:
        row = next(r for r in cohort["agentic_baseline_48"] if r["instance_id"] == task)
        path = ROOT / row["result_path"]
        if sha(path) != row["result_sha256"] or canonical.count(task) != 1:
            raise ValueError("baseline or canonical index changed")
        saved = read(path)
        snapshot_name = saved.get("server_config_snapshot")
        snapshot_sha = saved.get("server_config_sha256")
        snapshot = path.parent / snapshot_name if snapshot_name else None
        linked = bool(snapshot and snapshot_sha and snapshot.is_file() and sha(snapshot) == snapshot_sha)
        if snapshot_sha and not linked:
            raise ValueError("historical server snapshot hash mismatch")
        controls.append({
            "canonical_task_number": canonical.index(task) + 1, "instance_id": task,
            "result_path": row["result_path"], "result_sha256": row["result_sha256"],
            "controls": {k: {"present": k in saved, "value": saved.get(k)} for k in (
                "model_revision", "harness_version", "runner_revision", "grader_version",
                "grader_image_id", "context_window", "max_output_tokens_per_call",
                "sampling", "max_steps", "tool_timeout_seconds", "episode_timeout_seconds",
                "server_url", "started_at")},
            "hash_linked_server_snapshot": linked,
            "server_snapshot": read(snapshot) if linked else None,
        })

    format_config_path = LAB / "configs/agentic_serialized_fp8_format_v1.json"
    provenance = read(format_config_path)
    model = ROOT / provenance["source_root"]
    for name, expected in provenance["source_sha256"].items():
        if sha(model / name) != expected:
            raise ValueError("source metadata changed: " + name)
    revision = (model / ".cache/huggingface/download/config.json.metadata").read_text().splitlines()[0]
    if revision != provenance["source_revision"]:
        raise ValueError("source revision changed")
    index = read(model / "model.safetensors.index.json")
    config = read(model / "config.json")["text_config"]
    layers, others, seen, headers = Counter(), Counter(), set(), []
    for name in sorted(set(index["weight_map"].values())):
        shard = model / name
        with shard.open("rb") as stream:
            length_bytes = stream.read(8)
            length = struct.unpack("<Q", length_bytes)[0]
            if length > 16_000_000:
                raise ValueError("oversized header")
            header_bytes = stream.read(length)
        header = json.loads(header_bytes)
        headers.append({"path": str(shard.relative_to(ROOT)), "header_bytes_read": 8 + length,
                        "header_sha256": hashlib.sha256(length_bytes + header_bytes).hexdigest()})
        for tensor, meta in header.items():
            if tensor == "__metadata__":
                continue
            size = meta["data_offsets"][1] - meta["data_offsets"][0]
            if (tensor in seen or index["weight_map"].get(tensor) != name or
                    meta["dtype"] != "BF16" or size != math.prod(meta["shape"]) * 2):
                raise ValueError("tensor header/index mismatch: " + tensor)
            seen.add(tensor)
            match = re.match(r"model.language_model.layers\.(\d+)\.", tensor)
            if match:
                layers[int(match[1])] += size
            else:
                others["vision" if tensor.startswith("model.visual.") else tensor] += size
    if seen != set(index["weight_map"]) or sum(layers.values()) + sum(others.values()) != index["metadata"]["total_size"]:
        raise ValueError("incomplete header inventory")
    if set(layers) != set(range(64)) or set(others) != {
            "vision", "lm_head.weight", "model.language_model.embed_tokens.weight",
            "model.language_model.norm.weight"}:
        raise ValueError("unexpected model layout")

    pp_path = SITE / "distributed/utils.py"
    tree = ast.parse(pp_path.read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "get_pp_indices")
    scope = {"envs": SimpleNamespace(VLLM_PP_LAYER_PARTITION=None),
             "logger": SimpleNamespace(info=lambda *args: None)}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(pp_path), "exec"), scope)
    kv_bytes_per_token_layer = 2 * config["num_key_value_heads"] * config["head_dim"] * 2
    stages = {}
    for pp_size in (3, 6):
        rows = []
        for rank in range(pp_size):
            start, end = scope["get_pp_indices"](64, rank, pp_size)
            full = sum(config["layer_types"][i] == "full_attention" for i in range(start, end))
            weights = sum(layers[i] for i in range(start, end))
            weights += others["vision"] + others["model.language_model.embed_tokens.weight"]
            if rank == pp_size - 1:
                weights += others["lm_head.weight"] + others["model.language_model.norm.weight"]
            rows.append({"rank": rank, "start_layer": start, "end_layer_exclusive": end,
                         "full_attention_layers": full, "bf16_checkpoint_weight_bytes": weights,
                         "weights_plus_one_sequence_kv_gib": {
                             str(length): (weights + full * length * kv_bytes_per_token_layer) / GIB
                             for length in (32768, 65536, 262144)}})
        stages[str(pp_size)] = rows
    source_paths = [pp_path, SITE / "model_executor/models/qwen3_5.py",
                    SITE / "model_executor/models/qwen3_next.py", SITE / "model_executor/models/utils.py",
                    SITE / "model_executor/models/interfaces.py", SITE / "config/cache.py"]
    nearby = sorted((ROOT / "benchmarks/results/agentic-27b").glob("server_config_2026*_gpus_0_1_5.json"))
    manifest_path = LAB / "configs/agentic_fp8_screen_channel_v2_07.json"
    manifest = read(manifest_path)
    return {
        "schema": "agentic_matched_controls_cpu_audit_v1", "status": "cpu_evidence_only_no_launch",
        "created_utc": datetime.now(timezone.utc).isoformat(), "collector_sha256": sha(Path(__file__)),
        "cohort_sha256": COHORT_SHA, "format_provenance_sha256": sha(format_config_path),
        "source_revision": revision, "source_tensor_count": len(seen),
        "source_tensor_bytes": index["metadata"]["total_size"], "source_headers": headers,
        "per_layer_checkpoint_bytes": dict(sorted(layers.items())), "outside_layers_bytes": dict(others),
        "installed_vllm_source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in source_paths},
        "pipeline_partition_function": ast.get_source_segment(pp_path.read_text(), function),
        "assumptions": {"tensor_parallel_size": 1, "default_layer_partition": True,
            "bf16_weight_storage": True, "bf16_kv_storage": True, "no_offload": True,
            "vision_and_embedding_constructed_on_each_pp_stage": True,
            "lm_head_and_final_norm_last_stage_only": True, "sequence_count_for_kv": 1},
        "kv_bytes_per_token_per_full_attention_layer": kv_bytes_per_token_layer,
        "bf16_pipeline_lower_bound": stages, "historical_first24_controls": controls,
        "hash_linked_historical_server_snapshots": sum(r["hash_linked_server_snapshot"] for r in controls),
        "unlinked_historical_server_config_witnesses": [{"path": str(p.relative_to(ROOT)),
            "sha256": sha(p), "snapshot": read(p)} for p in nearby],
        "current_fp8_manifest": {"path": str(manifest_path.relative_to(ROOT)),
            "sha256": sha(manifest_path), "server_argv": manifest["server_argv"],
            "resource_request": manifest["resource_request"], "comparison_note": manifest["comparison_note"]},
        "limitations": [
            "Header bytes and installed construction source imply an optimistic layout estimate; no model instantiation or CUDA allocation was performed.",
            "Weight padding, dtype expansion, recurrent states, cache block rounding, CUDA graphs, workspaces, allocator overhead and runtime activations are omitted.",
            "A lower bound below device capacity does not prove a configuration fits; no source-independent universal hardware impossibility is claimed.",
            "Unlinked server configuration witnesses do not attest the server parameters for a particular historical episode.",
            "The FP8 screen is an operational screen with unmatched historical controls, not a precision-only comparison.",
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    report = audit()
    path = LAB / "experiments/AGENTICMATCHEDCONTROLSCPU1.json"
    if args.write:
        with path.open("x") as stream:
            json.dump(report, stream, indent=2, sort_keys=True)
            stream.write("\n")
    print(json.dumps({"report": str(path) if args.write else None,
        "historical_hash_linked_server_snapshots": report["hash_linked_historical_server_snapshots"],
        "bf16_pp3_stages": report["bf16_pipeline_lower_bound"]["3"]}, indent=2))


if __name__ == "__main__":
    main()
