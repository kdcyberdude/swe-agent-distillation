"""CPU verify independent CURRENT head values on exact original ordinary calls."""
import hashlib
import json
import math
import os
from functools import lru_cache
from pathlib import Path

import fresh_grounded_K6_common_v1 as capture
import native_current_density_probe_v1 as source
import native_current_head_capture_v1 as head
from live_sampler_binding_v2 import bind_captured_completion


@lru_cache(maxsize=2)
def receipt_index(artifact, manifest_sha256, invocation_id):
    """Index filenames once per finalized actor epoch, without reading every token."""
    directory = Path(artifact) / "capture"
    table, terminals = {}, {}
    for entry in os.scandir(directory):
        if not entry.is_file(follow_symlinks=False) or not entry.name.endswith(".json"):
            continue
        path = Path(entry.path)
        if entry.name.startswith("terminal-"):
            row = source.load(path)
            external = row["request_id"]
            source.require(external not in terminals, "Duplicate native external terminal")
            terminals[external] = (path, row)
            continue
        for prefix in ("worker", "current-head-raw", "current-head-worker"):
            start = prefix + "-"
            if entry.name.startswith(start):
                pid, digest, position = entry.name[len(start):-5].split("-")
                table.setdefault((prefix, int(pid), digest), []).append((int(position), path))
                break
    for key in table:
        table[key].sort()
    return table, terminals


def verify_density_rows(case, workers, raw, committed):
    n = len(case["generated"])
    source.require([row["position"] for row in workers] == [row["position"] for row in raw]
        == [row["position"] for row in committed] == list(range(n)), "Every original head action required")
    prompt_sha = hashlib.sha256(json.dumps(case["prompt"], separators=(",", ":")).encode()).hexdigest()
    values = []
    for position, (behavior, current, commit, token) in enumerate(zip(workers, raw, committed, case["generated"], strict=True)):
        value = current["current_native_logprob"]
        source.require(type(value) in (float, int) and math.isfinite(value) and value <= 0
            and behavior["sampled_token_id"] == current["selected_token_id"] == commit["selected_token_id"] == token
            and behavior["native_request_id"] == current["native_request_id"] == commit["native_request_id"]
            and behavior["prompt_sha256"] == current["prompt_sha256"] == commit["prompt_sha256"] == prompt_sha
            and current["prompt_token_count"] == commit["prompt_token_count"] == len(case["prompt"])
            and current["prediction_position"] == len(case["prompt"]) + position - 1
            and current["density_basis"] == commit["density_basis"] == head.BASIS
            and current["current_native_logprob"] == commit["current_native_logprob"]
            and current["raw_logits_bytes_unchanged"] is True
            and current["raw_logits_sha256_before"] == current["raw_logits_sha256_after"]
            and all(current[key] is False and commit[key] is False for key in (
                "sampler_logprobs_read_as_current", "HTTP_behavior_read_as_current",
                "forced_sampling_logprobs_used_as_current", "trace_replay_enabled"))
            and current["policy_unchanged_single_update_required"] is True
            and commit["policy_unchanged_single_update_required"] is True,
            "Independent current head/unchanged logits/actual committed action differs")
        values.append(value)
    return values


def verify_call(binding, case, http_spec):
    capture.validate_binding(binding)
    actor = binding["acting"]
    artifact = Path(actor["artifact_root"]).resolve()
    manifest_path = artifact / "manifest.json"
    manifest = source.load(manifest_path)
    source.require(binding["policy"] == {"version": "base", "alias": source.MODEL,
        "checkpoint": manifest["current_head_capture"]["policy_checkpoint"]}
        and manifest["current_head_capture"]["base_checkpoint_sha256"] == head.BASE_SHA,
        "Updated current head requires separately admitted all3PP adapter-byte witness")
    http = source.checked(http_spec)
    request_bytes, response_bytes = http["request_body_utf8"].encode(), http["response_body_utf8"].encode()
    source.require(http["http_status"] == 200 and http["endpoint"] == binding["acting"]["base_url"] + "/chat/completions"
        and hashlib.sha256(request_bytes).hexdigest() == http["request_body_sha256"]
        and hashlib.sha256(response_bytes).hexdigest() == http["response_body_sha256"], "Original raw head HTTP changed")
    body, response = json.loads(request_bytes), json.loads(response_bytes)
    source.require(body["model"] == binding["policy"]["alias"] and response["model"] == binding["policy"]["alias"]
        and response["prompt_token_ids"] == case["prompt"]
        and response["choices"][0]["token_ids"] == case["generated"]
        and case["action_positions"] == list(range(len(case["prompt"]), len(case["prompt"]) + len(case["generated"])))
        and len(case["prompt"]) + len(case["generated"]) <= 32768, "Whole exact original head P/T required")
    if "native_join" in case:
        source.require(case["native_join"]["raw_request_sha256"] == http["request_body_sha256"]
            and case["native_join"]["raw_response_sha256"] == http["response_body_sha256"], "Original captured HTTP was substituted")
    manifest_sha = source.sha(manifest_path)
    source.require(source.load(actor["owner_path"]) == actor["original_service_owner"]
        and source.sha(artifact / "server_config.json") == actor["server_config_sha256"]
        and source.load(artifact / "parent_admission_v1.json")["manifest_sha256"] == manifest_sha
        and manifest["current_head_capture"]["density_basis"] == head.BASIS
        and manifest["current_head_capture"]["policy_checkpoint"] == binding["policy"]["checkpoint"]
        and manifest["current_head_capture"]["base_checkpoint_sha256"] == head.BASE_SHA
        and manifest["current_head_capture"]["single_update_only"] is True, "Actual head actor epoch/configuration changed")
    for path in (Path(head.__file__).resolve(), Path(head.ordinary.__file__).resolve(),
        source.ROOT / "benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/worker/gpu/sample/sampler.py"):
        source.require(manifest["source_sha256"].get(str(path.relative_to(source.ROOT))) == source.sha(path),
            "Actual independent current scorer/source pin changed")
    invocation = actor["original_service_owner"]["invocation_id"]
    table, terminals = receipt_index(str(artifact), manifest_sha, invocation)
    terminal_path, terminal = terminals[response["id"]]
    native = terminal["native_request_id"]
    digest = hashlib.sha256(native.encode()).hexdigest()
    last = next(worker for worker in actor["workers"] if worker["pp_rank"] == 2)
    installed = source.load(artifact / "imports" / f'current-head-{last["pid"]}.json')
    source.require(installed["pid"] == last["pid"] and installed["invocation_id"] == invocation
        and installed["manifest_sha256"] == manifest_sha and installed["density_basis"] == head.BASIS
        and installed["source_sha256"] == manifest["source_sha256"]
        and installed["policy_unchanged_single_update_required"] is True
        and installed["trace_replay_enabled"] is False, "Actual independent head install witness changed")
    paths = {prefix: [path for _, path in table.get((prefix, last["pid"], digest[:24]), [])]
        for prefix in ("worker", "current-head-raw", "current-head-worker")}
    workers, raw, committed = [list(map(source.load, paths[prefix])) for prefix in paths]
    joined = bind_captured_completion(steps=workers, terminal=terminal, request_body=body, response=response, http_status=200)
    source.require(joined["generated_token_ids"] == case["generated"]
        and [worker["sampling_logprob"] for worker in workers] == case["server_scores"], "Original behavior changed")
    current = verify_density_rows(case, workers, raw, committed)
    raw_by_name = {path.name: path for path in paths["current-head-raw"]}
    for row in raw + committed:
        source.require(row["pid"] == last["pid"] and row["invocation_id"] == invocation
            and row["actor_manifest_sha256"] == manifest_sha and row["policy_version"] == "base"
            and row["policy_checkpoint"] == binding["policy"]["checkpoint"]
            and row["base_checkpoint_sha256"] == head.BASE_SHA, "Current head worker/policy epoch changed")
    for row in committed:
        source.require(source.sha(raw_by_name[row["raw_current_receipt"]]) == row["raw_current_receipt_sha256"],
            "Current committed/raw receipt link changed")
    proof = source.checkpoint_gate(binding["current_checkpoint_full_hash_and_identity"])
    links = []
    for worker in actor["workers"]:
        rank, pid = worker["pp_rank"], worker["pid"]
        paths_pp = [artifact / "resident" / name for name in (
            f"resident-pp{rank}-{pid}.json", f"request-pp{rank}-{pid}-{digest}.json", f"post-request-pp{rank}-{pid}-{digest}.json")]
        r, a, b = [source.load(path) for path in paths_pp]
        common = {"schema_version": 1, "pid": pid, "pp_rank": rank, "policy_version": "base",
            "loaded_lora_adapter_ids": [], "invocation_id": invocation, "boot_id": proof["boot_id"]}
        identity = proof["current_file_identity"]
        checkpoint = r["checkpoint"]
        source.require(Path(worker["resident_path"]) == paths_pp[0] and worker["resident_sha256"] == source.sha(paths_pp[0])
            and all(record.get(key) == value for record in (r, a, b) for key, value in common.items())
            and a["event"] == "zero_adapter_request_registered"
            and b["event"] == "selected_base_unchanged_after_native_finish"
            and a["native_request_id"] == b["native_request_id"] == native and a["lora_request"] is None
            and a["prompt_sha256"] == raw[0]["prompt_sha256"] and a["prompt_token_count"] == len(case["prompt"])
            and a["resident_receipt_sha256"] == b["resident_receipt_sha256"] == source.sha(paths_pp[0])
            and b["request_receipt_sha256"] == source.sha(paths_pp[1]) and b["selected_base_identity_unchanged"] is True
            and b["selected_tensors"] == r["selected_tensors"] and b["quant_samples"] == r["quant_samples"]
            and b["time_ns"] >= a["time_ns"]
            and (checkpoint["device"], checkpoint["inode"], checkpoint["size_bytes"], checkpoint["mtime_ns"])
                == tuple(identity[key] for key in ("device", "inode", "size", "mtime_ns"))
            and checkpoint["recorded_full_sha256"] == proof["sha256"], "All3PP current base/zero-adapter immutability differs")
        links.append({"pp_rank": rank, "receipts": [{"path": str(path), "sha256": source.sha(path)} for path in paths_pp]})
    return {"current_native_logprobs": current, "response_id": response["id"], "action_positions": case["action_positions"],
        "density_basis": head.BASIS, "policy_unchanged_single_update_required": True,
        "forced_sampling_logprobs_used_as_current": False, "original_behavior_scores_replaced": False,
        "strict_current_native_vs_behavior": source.parity(current, case["server_scores"]),
        "native_terminal": {"path": str(terminal_path), "sha256": source.sha(terminal_path)},
        "all3PP_base_zero_LoRA_receipts": links, "shared_backbone_not_independent_full_policy_forward": True,
        "full_resident_weights_byte_equivalence_claim": False}
