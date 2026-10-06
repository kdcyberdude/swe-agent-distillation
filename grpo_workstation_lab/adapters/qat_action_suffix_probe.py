"""No-update, six-rank action-suffix invariance probe for the frozen Q0S2 2048-ID case."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys

from live_parity_replay import validate_capture
from qat_policy_parity import sha256
from qat_train import BASE, ROOT, init_qat_fsdp2_policy

LAB = ROOT / "grpo_workstation_lab"
FROZEN = LAB / "experiments/Q0S2/predeclared_cases.json"
CAPTURE = LAB / "experiments/Q0S2/live_capture.json"
FROZEN_SHA256 = "19d3fd1db3a1b1f45e8ba0a024a119f9f7f901a0402bd323e60492aeba8c7bf6"
CAPTURE_SHA256 = "ae4eea059771cd83bd34b8dbedb525e8b3b6b9d9f70675376fe2124c5de47b4b"
CASE_NAME = "tool_observation_prefix_2048"
PROMPT_LENGTH = 2048
ACTION_COUNT = 8


def frozen_action_ids(frozen: dict, capture: dict) -> tuple[list[int], list[int]]:
    """Reject missing, substituted, or incomplete prompt and generated token IDs."""
    original = [case for case in frozen.get("cases", []) if case.get("name") == CASE_NAME]
    observed = [case for case in capture.get("cases", []) if case.get("name") == CASE_NAME]
    if len(original) != 1 or len(observed) != 1:
        raise ValueError("Expected exactly one frozen and captured 2048-ID case")
    if original[0].get("kind") != "sliding_gt1024" or observed[0].get("kind") != "sliding_gt1024":
        raise ValueError("Q0S2 case kind changed")
    prompt = original[0].get("prompt_token_ids")
    selected = observed[0].get("selected", {})
    output = selected.get("output_token_ids")
    if (not isinstance(prompt, list) or len(prompt) != PROMPT_LENGTH
            or not isinstance(output, list) or len(output) != ACTION_COUNT
            or any(type(token) is not int or token < 0 for token in prompt + output)
            or observed[0].get("request", {}).get("prompt") != prompt
            or selected.get("prompt_token_ids") != prompt
            or len(selected.get("selected_output_logprobs", [])) != ACTION_COUNT):
        raise ValueError("Frozen/live prompt or eight generated action IDs incomplete or changed")
    return prompt, output


def compare_actions(prefix_scores: list[float], full_scores: list[float]) -> dict:
    if len(prefix_scores) != ACTION_COUNT or len(full_scores) != ACTION_COUNT:
        raise ValueError("Expected one prefix and full-context score per action")
    if any(type(value) not in (int, float) or not math.isfinite(value)
           for value in prefix_scores + full_scores):
        raise ValueError("Nonfinite or missing action score")
    delta = [full - prefix for prefix, full in zip(prefix_scores, full_scores)]
    absolute = [abs(value) for value in delta]
    return {
        "signed_delta_definition": "full_context_logprob - original_action_prefix_logprob",
        "per_action": [
            {"action_index": index, "selected_position": PROMPT_LENGTH + index,
             "prefix_length": PROMPT_LENGTH + index + 1,
             "prefix_logprob": prefix_scores[index], "full_logprob": full_scores[index],
             "signed_delta_nats": delta[index], "absolute_delta_nats": absolute[index]}
            for index in range(ACTION_COUNT)
        ],
        "mean_absolute_nats": sum(absolute) / ACTION_COUNT,
        "max_absolute_nats": max(absolute),
        "max_action_index": absolute.index(max(absolute)),
        "within_provisional_action_limits": sum(absolute) / ACTION_COUNT <= 0.02
                                            and max(absolute) <= 0.10,
    }


def score_actions(policy, ids, positions, resum):
    from torch.nn.attention import SDPBackend, sdpa_kernel
    with sdpa_kernel(backends=[SDPBackend.MATH]):
        hidden = policy(ids.unsqueeze(0)).squeeze(0)
    values = resum.selected_logprobs(hidden, policy.lm_head, ids, positions,
                                      chunk_size=8, softcap=30)
    result = values.float().cpu().tolist()
    del hidden, values
    if len(result) != len(positions) or any(not math.isfinite(x) for x in result):
        raise ValueError("Missing or nonfinite selected action score")
    return result


def run(output_dir: Path) -> None:
    if (os.environ.get("QAT_LAB_GPU_LEASE") != "1"
            or os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID"
            or os.environ.get("CUDA_VISIBLE_DEVICES") != "0,1,2,3,4,5"):
        raise RuntimeError("Parent six-GPU PCI-ordered lease required")
    import torch
    import torch.distributed as dist
    sys.path.insert(0, str(ROOT / "benchmarks"))
    import resum_training as resum
    from qat_full_update import verify_rank_device_identity

    rank = int(os.environ["LOCAL_RANK"])
    identity = verify_rank_device_identity(rank)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    try:
        if dist.get_world_size() != 6:
            raise ValueError("Exactly six ranks required")
        bundle = [None]
        if rank == 0:
            try:
                if any((output_dir / f"rank_{index}.json").exists() for index in range(6)):
                    raise FileExistsError("Action-suffix result already exists")
                if sha256(FROZEN) != FROZEN_SHA256 or sha256(CAPTURE) != CAPTURE_SHA256:
                    raise ValueError("Frozen case or live capture bytes changed")
                frozen = json.loads(FROZEN.read_text())
                capture, _ = validate_capture(CAPTURE)
                prompt, output = frozen_action_ids(frozen, capture)
                bundle[0] = {"prompt": prompt, "output": output,
                             "source_sha256": capture["server_identity"]["source_sha256"]}
            except Exception as exc:
                bundle[0] = {"error": f"{type(exc).__name__}: {exc}"}
        dist.broadcast_object_list(bundle, src=0)
        if "error" in bundle[0]:
            raise ValueError(bundle[0]["error"])
        prompt, output = bundle[0]["prompt"], bundle[0]["output"]
        policy = resum.make_policy(BASE, rank=32, alpha=64, attention_backend="sdpa")
        if policy.config.final_logit_softcapping != 30:
            raise ValueError("Unexpected final logit softcap")
        policy, _ = init_qat_fsdp2_policy(policy, BASE)
        policy.eval()
        full_ids = torch.tensor(prompt + output, dtype=torch.long, device="cuda")
        action_positions = torch.arange(PROMPT_LENGTH, PROMPT_LENGTH + ACTION_COUNT,
                                        dtype=torch.long, device="cuda")
        with torch.no_grad():
            full_scores = score_actions(policy, full_ids, action_positions, resum)
            prefix_scores = []
            for index in range(ACTION_COUNT - 1):
                prefix_ids = full_ids[:PROMPT_LENGTH + index + 1]
                prefix_scores.extend(score_actions(policy, prefix_ids,
                                                   action_positions[index:index + 1], resum))
            prefix_scores.append(full_scores[-1])  # Last action's prefix is the full input.
        token_ids_sha256 = hashlib.sha256(json.dumps({"prompt": prompt, "output": output},
                                                      separators=(",", ":")).encode()).hexdigest()
        report = {
            "schema_version": 1, "rank_identity": identity,
            "policy": "exact QAT base + zero rank-32 q/v LoRA", "source_model": BASE.name,
            "attention_backend": "sdpa", "sdpa_kernel": "math", "optimizer_step": False,
            "case_name": CASE_NAME, "prompt_length": PROMPT_LENGTH,
            "generated_action_token_ids": output, "exact_token_ids_sha256": token_ids_sha256,
            "frozen_cases_sha256": FROZEN_SHA256, "capture_sha256": CAPTURE_SHA256,
            "source_model_sha256": bundle[0]["source_sha256"],
            "comparison": compare_actions(prefix_scores, full_scores),
            "peak_cuda_allocated_gib": torch.cuda.max_memory_allocated(rank) / 2**30,
            "peak_cuda_reserved_gib": torch.cuda.max_memory_reserved(rank) / 2**30,
            "qualified_for_optimizer": False,
        }
        with (output_dir / f"rank_{rank}.json").open("x") as stream:
            json.dump(report, stream, indent=2)
            stream.write("\n")
    finally:
        dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    run(parser.parse_args().output_dir)


if __name__ == "__main__":
    main()
