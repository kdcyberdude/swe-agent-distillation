"""Prospective six-rank, no-update learner replay of v3 task #5 FIRST.

All action IDs are scored in one full root-FSDP forward. Four fixed action
positions are also checked in short incremental-prefix forwards. GPU use
requires the separately admitted six-card lease; this file does not launch it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys

from qat_train import BASE, ROOT, init_qat_fsdp2_policy

LAB = ROOT / "grpo_workstation_lab"
CAPTURE_DIR = LAB / "experiments/APV3FIRST5090ZERO0/capture"
INPUT = CAPTURE_DIR / "input_manifest.json"
ACTION = CAPTURE_DIR / "action_capture.json"
CONTRACT = LAB / "configs/action_parity_contract_v3.json"
RUN_MANIFEST = LAB / "experiments/APV3FIRSTREPLAY0/manifest.json"
INPUT_SHA = "51167e8f532a263a377768184b10f5d40c5db3474c56981ed0eb26ad251e444a"
ACTION_SHA = "2f41fe1405bf30f07aa3268fac41ba4680eb76147c44ef05da58b3f81302b3d2"
CONTRACT_SHA = "1cc160e353b3ce8c11d041deb7233940037a7174f2fc1de5b4c82c33dfa82bb3"
BASE_SHA = "1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20"
UUIDS = ["GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4",
         "GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67",
         "GPU-ef79a5da-b848-4f9d-0757-fef2c475b445",
         "GPU-7e8e4db9-0d09-83aa-6c18-5107564e3dc7",
         "GPU-7cd4029c-4d25-a4fb-f511-553261bcb77c",
         "GPU-1738707b-dfa6-96df-839a-a291d4272011"]
PROMPT_COUNT = 1302
ACTION_COUNT = 183
MEAN_LIMIT = 0.02
MAX_LIMIT = 0.10
PREFIX_ACTION_INDICES = {"first": 0, "sliding_active": 1,
                         "midpoint": 91, "last": 182}
PEAK_ESTIMATE_GIB = (23.0, 23.0, 21.0, 21.0, 21.0, 23.0)
ALLOCATOR_CAP_GIB = (22.0, 22.0, 20.0, 20.0, 20.0, 22.0)


def file_sha(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def validate_code_pins() -> dict:
    manifest = json.loads(RUN_MANIFEST.read_text())
    pins = manifest.get("code_sha256") or {}
    expected = {"grpo_workstation_lab/adapters/replay_v3_first.py",
                "grpo_workstation_lab/adapters/qat_train.py",
                "grpo_workstation_lab/adapters/qat_full_update.py",
                "grpo_workstation_lab/adapters/qat_load_probe.py",
                "benchmarks/resum_training.py"}
    _require(manifest.get("id") == "APV3FIRSTREPLAY0" and set(pins) == expected,
             "replay code pin set differs")
    for name, value in pins.items():
        _require(file_sha(ROOT / name) == value, f"replay source changed: {name}")
    return manifest


def validate_capture() -> dict:
    """CPU-only exact-input validation. No model weights are read here."""
    _require(file_sha(CONTRACT) == CONTRACT_SHA and file_sha(INPUT) == INPUT_SHA and
             file_sha(ACTION) == ACTION_SHA, "frozen contract/input/action bytes changed")
    manifest = json.loads(INPUT.read_text())
    capture = json.loads(ACTION.read_text())
    _require(manifest.get("status") == "frozen_before_own_sampling" and
             capture.get("status") == "captured" and
             manifest.get("v3_contract_sha256") == CONTRACT_SHA and
             capture.get("v3_contract_sha256") == CONTRACT_SHA and
             capture.get("input_manifest_sha256") == INPUT_SHA and
             capture.get("reset_receipt_sha256") == manifest.get("reset_receipt_sha256") and
             manifest.get("case_id") == capture.get("case_id") == "APV2-F14301-FIRST" and
             manifest.get("task_number") == 5 and
             manifest.get("instance_id") == "fastapi_14301" and
             manifest.get("fixed_seed") == manifest.get("seed") == 202609281751 and
             manifest.get("policy_condition") == "zero_adapter" and
             manifest.get("policy_version") == "qat-base" and
             manifest.get("adapter_sha256") is None and
             manifest.get("actor_call_count_before") == 0 and
             capture.get("probability_basis") == "raw_logprobs" and
             capture.get("worker_stability", {}).get("status") ==
             "stable_process_configuration" and
             manifest.get("serving_gpu_uuids") == [UUIDS[i] for i in (0, 1, 5)] and
             manifest.get("model_safetensors_archived_sha256") == BASE_SHA and
             capture.get("http_status") == 200,
             "v3 first capture identity or zero-adapter provenance differs")
    action = capture.get("action") or {}
    prompt, generated = action.get("prompt_token_ids"), action.get("generated_token_ids")
    scores = action.get("selected_raw_model_logprobs")
    _require(isinstance(prompt, list) and len(prompt) == PROMPT_COUNT and
             isinstance(generated, list) and len(generated) == ACTION_COUNT and
             all(type(value) is int and value >= 0 for value in prompt + generated) and
             isinstance(scores, list) and len(scores) == ACTION_COUNT and
             all(type(value) in (int, float) and math.isfinite(value) for value in scores) and
             prompt == manifest.get("prompt_token_ids") and
             manifest.get("prompt_token_ids_sha256") ==
             digest(json.dumps(prompt, separators=(",", ":")).encode()) and
             capture.get("natural_action_token_count") == ACTION_COUNT and
             capture.get("meets_v3_natural_16_token_coverage") is True,
             "exact 1302/183 IDs or raw action scores are missing")
    _require(file_sha(CAPTURE_DIR / "action.request.body") ==
             manifest.get("chat_request_sha256") == capture.get("request_body_sha256") and
             file_sha(CAPTURE_DIR / "action.response.body") ==
             capture.get("response_body_sha256") and
             file_sha(CAPTURE_DIR / "tokenize.request.body") ==
             manifest.get("tokenize_request_sha256") and
             file_sha(CAPTURE_DIR / "tokenize.response.body") ==
             manifest.get("tokenize_response_sha256"),
             "raw HTTP body hash differs")
    request = json.loads((CAPTURE_DIR / "action.request.body").read_text())
    response = json.loads((CAPTURE_DIR / "action.response.body").read_text())
    tokenize_request = json.loads((CAPTURE_DIR / "tokenize.request.body").read_text())
    tokenize_response = json.loads((CAPTURE_DIR / "tokenize.response.body").read_text())
    choice = response.get("choices", [{}])[0]
    _require(request.get("messages") == manifest.get("messages") ==
             tokenize_request.get("messages") and
             request.get("tools") == manifest.get("tools") ==
             tokenize_request.get("tools") and
             request.get("model") == tokenize_request.get("model") and
             tokenize_response.get("tokens") == prompt and
             response.get("prompt_token_ids") == prompt and
             choice.get("token_ids") == generated and
             choice.get("finish_reason") == "tool_calls" and
             len(request["messages"]) == 2 and
             [item.get("role") for item in request["messages"]] == ["system", "user"] and
             manifest.get("chat_template_settings") ==
             {"add_generation_prompt": True, "chat_template_kwargs": None} and
             request.get("seed") == 202609281751 and request.get("max_tokens") == 1024 and
             request.get("temperature") == request.get("top_p") == 1 and
             request.get("top_k") == request.get("min_p") == 0 and
             request.get("logprobs") is True and request.get("return_token_ids") is True and
             request.get("return_tokens_as_token_ids") is True,
             "raw request/response or first-call causal context differs")
    _require(manifest.get("first_request_messages_sha256") == digest(json.dumps(
                 request["messages"], sort_keys=True, separators=(",", ":"),
                 ensure_ascii=False).encode()) and
             manifest.get("first_request_tools_sha256") == digest(json.dumps(
                 request["tools"], sort_keys=True, separators=(",", ":"),
                 ensure_ascii=False).encode()),
             "pre-action message/tool hashes differ")
    # The entire original prompt (including tool schema) is masked. FIRST has
    # no preceding tool output or copied summary; all 183 generated IDs count.
    return {"prompt": prompt, "generated": generated, "server_scores": scores,
            "action_positions": list(range(PROMPT_COUNT, PROMPT_COUNT + ACTION_COUNT)),
            "action_mask": [0] * PROMPT_COUNT + [1] * ACTION_COUNT,
            "context": {"roles": ["system", "user"], "preceding_tool_messages": 0,
                        "copied_summary_tokens": 0, "prompt_masked": PROMPT_COUNT,
                        "generated_action_scored": ACTION_COUNT}}


def compare_scores(server: list[float], learner: list[float]) -> dict:
    _require(len(server) == len(learner) == ACTION_COUNT and
             all(type(value) in (int, float) and math.isfinite(value)
                 for value in server + learner), "missing or nonfinite action scores")
    signed = [new - old for old, new in zip(server, learner)]
    absolute = [abs(value) for value in signed]
    ratios = [math.exp(max(-20, min(20, value))) for value in signed]
    return {"signed_delta_definition": "learner_raw_logprob - server_raw_logprob",
            "server_raw_logprobs": server, "learner_raw_logprobs": learner,
            "per_action_signed_delta_nats": signed,
            "per_action_absolute_delta_nats": absolute,
            "mean_absolute_nats": sum(absolute) / ACTION_COUNT,
            "max_absolute_nats": max(absolute),
            "sum_server_logprobs": sum(server), "sum_learner_logprobs": sum(learner),
            "importance_ratios": ratios,
            "clip_epsilon_diagnostic": 0.2,
            "learner_ratio_outside_clip_at_0p2": [ratio < 0.8 or ratio > 1.2
                                                   for ratio in ratios],
            "clip_decision_note": "Threshold crossing only; actual GRPO clipping also depends on advantage sign and behavior-policy definition.",
            "within_predeclared_limits": sum(absolute) / ACTION_COUNT <= MEAN_LIMIT
                                         and max(absolute) <= MAX_LIMIT}


def compare_prefix(full: list[float], prefix: list[float], action_index: int) -> dict:
    shared = action_index + 1
    _require(len(full) == ACTION_COUNT and len(prefix) == shared and
             all(math.isfinite(value) for value in prefix + full),
             "prefix/full action scores missing or nonfinite")
    signed = [full[i] - prefix[i] for i in range(shared)]
    absolute = [abs(value) for value in signed]
    return {"shared_action_count": shared, "selected_action_index": action_index,
            "selected_absolute_delta_nats": absolute[action_index],
            "mean_absolute_nats": sum(absolute) / shared,
            "max_absolute_nats": max(absolute),
            "within_predeclared_limits": sum(absolute) / shared <= MEAN_LIMIT
                                         and max(absolute) <= MAX_LIMIT}


def summarize_rank_results(gathered: list[dict]) -> dict:
    _require(len(gathered) == 6 and
             sorted(item["rank"] for item in gathered) == list(range(6)),
             "six distinct rank reports required")
    parity = all(item["parity_pass"] is True for item in gathered)
    suffix = all(item["suffix_sample_pass"] is True for item in gathered)
    return {"schema_version": 1,
            "status": "passed_bounded_replay" if parity and suffix else "failed_numerical_gate",
            "replay_manifest_sha256": file_sha(RUN_MANIFEST),
            "input_manifest_sha256": INPUT_SHA,
            "action_capture_sha256": ACTION_SHA,
            "v3_contract_sha256": CONTRACT_SHA,
            "all_six_per_rank_action_parity_pass": parity,
            "all_six_sampled_suffix_checks_pass": suffix,
            "full_per_action_prefix_invariance_verified": False,
            "rank_results": gathered, "optimizer_step": False,
            "qualified_for_optimizer": False}


def require_bounded_pass(summary: dict) -> None:
    _require(summary["status"] == "passed_bounded_replay",
             "prospective six-rank numerical gate failed")


def score(policy, ids, positions, resum):
    from torch.nn.attention import SDPBackend, sdpa_kernel
    with sdpa_kernel(backends=[SDPBackend.MATH]):
        hidden = policy(ids.unsqueeze(0)).squeeze(0)  # root FSDP path
    selected = resum.selected_logprobs(hidden, policy.lm_head, ids, positions,
                                        chunk_size=8, softcap=30)
    values = selected.float().cpu().tolist()
    del hidden, selected
    _require(len(values) == len(positions) and all(math.isfinite(x) for x in values),
             "selected action logprobs missing or nonfinite")
    return values


def memory_gate(dist, torch, rank: int, phase: str, required_free_gib: float) -> None:
    """Coordinate only at synchronized top-level boundaries, never inside hooks."""
    torch.cuda.synchronize(rank)
    free, total = torch.cuda.mem_get_info(rank)
    local = {"rank": rank, "phase": phase, "free_gib": free / 2**30,
             "total_gib": total / 2**30,
             "allocated_gib": torch.cuda.memory_allocated(rank) / 2**30,
             "reserved_gib": torch.cuda.memory_reserved(rank) / 2**30}
    gathered = [None] * 6
    dist.all_gather_object(gathered, local)
    print(json.dumps({"event": "memory_gate", **local}), flush=True)
    _require(all(row["phase"] == phase and row["free_gib"] >= required_free_gib
                 for row in gathered), f"coordinated {phase} free-memory gate failed")


def run(output_dir: Path) -> None:
    if (os.environ.get("QAT_LAB_GPU_LEASE") != "1" or
            os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID" or
            os.environ.get("CUDA_VISIBLE_DEVICES") != "0,1,2,3,4,5"):
        raise RuntimeError("parent six-GPU PCI-ordered lease required")
    import torch
    import torch.distributed as dist
    sys.path.insert(0, str(ROOT / "benchmarks"))
    import resum_training as resum
    from qat_full_update import verify_rank_device_identity
    from qat_load_probe import model_counts

    rank = int(os.environ["LOCAL_RANK"])
    _require(rank in range(6), "six ranks required")
    identity = verify_rank_device_identity(rank)
    _require(identity.get("gpu_uuid") == UUIDS[rank], "rank GPU UUID differs")
    torch.cuda.set_device(rank)
    total_gib = torch.cuda.get_device_properties(rank).total_memory / 2**30
    _require(PEAK_ESTIMATE_GIB[rank] + 2 <= total_gib,
             "estimated peak plus reserve exceeds device physical memory")
    torch.cuda.set_per_process_memory_fraction(ALLOCATOR_CAP_GIB[rank] / total_gib, rank)
    dist.init_process_group("nccl")
    try:
        _require(dist.get_world_size() == 6, "exactly six ranks required")
        payload = [None]
        if rank == 0:
            try:
                _require(all(not (output_dir / f"rank_{i}.json").exists()
                             for i in range(6)), "rank output already exists")
                validate_code_pins()
                case = validate_capture()
                _require(file_sha(BASE / "model.safetensors") == BASE_SHA,
                         "local packed QAT model bytes differ")
                for name, expected in json.loads(INPUT.read_text())["source_sha256"].items():
                    _require(file_sha(ROOT / name) == expected,
                             f"local QAT/source file differs: {name}")
                payload[0] = case
            except Exception as exc:
                payload[0] = {"error": f"{type(exc).__name__}: {exc}"}
        dist.broadcast_object_list(payload, src=0)
        _require("error" not in payload[0], str(payload[0].get("error")))
        case = payload[0]
        memory_gate(dist, torch, rank, "before_load", 22.0)
        policy = resum.make_policy(BASE, rank=32, alpha=64, attention_backend="sdpa")
        _require(policy.config.final_logit_softcapping == 30,
                 "Gemma4 final logit softcap differs")
        policy, _ = init_qat_fsdp2_policy(policy, BASE)
        policy.eval()
        counts = model_counts(policy)
        _require(counts["lora_parameters"] == 43827200 and
                 counts["frozen_base_parameters"] == 30697345280 and
                 counts["lora_tensor_count"] == 220 and
                 policy.lm_head.weight is policy.text_model.embed_tokens.weight,
                 "rank32 q/v parameter counts differ")
        lora_b = [(name, parameter) for name, parameter in policy.named_parameters()
                  if name.endswith("lora_B.weight")]
        _require(len(lora_b) == 110 and all(torch.count_nonzero(
                 parameter.to_local() if hasattr(parameter, "to_local") else parameter
                 ).item() == 0 for _, parameter in lora_b),
                 "zero q/v LoRA state differs")
        memory_gate(dist, torch, rank, "before_full_forward", 6.0)
        ids = torch.tensor(case["prompt"] + case["generated"], dtype=torch.long, device="cuda")
        positions = torch.tensor(case["action_positions"], dtype=torch.long, device="cuda")
        with torch.no_grad():
            full = score(policy, ids, positions, resum)
            torch.cuda.empty_cache()
            memory_gate(dist, torch, rank, "before_prefix_forwards", 4.0)
            prefixes = {}
            for label, index in PREFIX_ACTION_INDICES.items():
                end = PROMPT_COUNT + index + 1
                partial = (full if index == ACTION_COUNT - 1 else
                           score(policy, ids[:end], positions[:index + 1], resum))
                prefixes[label] = compare_prefix(full, partial, index)
                torch.cuda.empty_cache()
        comparison = compare_scores(case["server_scores"], full)
        peak = torch.cuda.max_memory_reserved(rank) / 2**30
        _require(peak <= PEAK_ESTIMATE_GIB[rank], "observed allocator peak exceeds estimate")
        report = {"schema_version": 1, "rank": rank, "rank_identity": identity,
                  "replay_manifest_sha256": file_sha(RUN_MANIFEST),
                  "input_manifest_sha256": INPUT_SHA, "action_capture_sha256": ACTION_SHA,
                  "v3_contract_sha256": CONTRACT_SHA, "local_base_sha256": BASE_SHA,
                  "policy": "exact packed QAT base + zero rank32 q/v LoRA",
                  "attention_backend": "math_sdpa", "root_fsdp_forward": True,
                  "prompt_length": PROMPT_COUNT, "generated_action_count": ACTION_COUNT,
                  "action_token_ids_sha256": digest(json.dumps(case["generated"],
                                                     separators=(",", ":")).encode()),
                  "mask": case["context"], "comparison": comparison,
                  "sampled_suffix_invariance": prefixes,
                  "full_per_action_prefix_invariance_verified": False,
                  "gradient_sensitivity_measured": False,
                  "peak_cuda_allocated_gib": torch.cuda.max_memory_allocated(rank) / 2**30,
                  "peak_cuda_reserved_gib": peak, "optimizer_step": False,
                  "qualified_for_optimizer": False}
        with (output_dir / f"rank_{rank}.json").open("x") as stream:
            json.dump(report, stream, indent=2)
            stream.write("\n")
        rank_result = {"rank": rank,
                       "parity_pass": comparison["within_predeclared_limits"],
                       "suffix_sample_pass": all(x["within_predeclared_limits"]
                                                 for x in prefixes.values()),
                       "rank_report_sha256": file_sha(output_dir / f"rank_{rank}.json")}
        gathered = [None] * 6
        dist.all_gather_object(gathered, rank_result)
        summary = summarize_rank_results(gathered)
        if rank == 0:
            with (output_dir / "replay.json").open("x") as stream:
                json.dump(summary, stream, indent=2)
                stream.write("\n")
        print(json.dumps({"event": "rank_complete", "rank": rank,
                          "parity_pass": rank_result["parity_pass"],
                          "suffix_sample_pass": rank_result["suffix_sample_pass"],
                          "peak_reserved_gib": peak}), flush=True)
        require_bounded_pass(summary)
    finally:
        dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    run(parser.parse_args().output_dir)


if __name__ == "__main__":
    main()
