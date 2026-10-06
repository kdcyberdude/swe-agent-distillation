"""Exact NATURAL17 action replay on the existing six-rank no-update scorer."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import replay_v3_first as replay

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "grpo_workstation_lab"
CAPTURE = LAB / "experiments/VLLM30V2NATURAL17"
OUT = LAB / "experiments/NATURAL17LEARNERREPLAY3"
MANIFEST = OUT / "manifest.json"
CONTRACT = LAB / "configs/action_parity_contract_v3.json"
UNIT = "grpo-lab-vllm30v2natural17.service"
BASE_SHA = "1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20"


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def validate_sources(manifest: dict) -> None:
    require(manifest.get("id") == "NATURAL17LEARNERREPLAY3"
            and manifest.get("optimizer_step") is False
            and manifest.get("qualified_for_optimizer") is False
            and manifest.get("base_sha256") == BASE_SHA,
            "No-update or source model contract differs")
    require(replay.file_sha(CONTRACT) == manifest["contract_sha256"],
            "Frozen parity contract changed")
    for name, expected in manifest["code_sha256"].items():
        require(replay.file_sha(ROOT / name) == expected, f"Source hash mismatch: {name}")


def validate_capture(root: Path = CAPTURE, manifest: dict | None = None) -> dict:
    manifest = json.loads(MANIFEST.read_text()) if manifest is None else manifest
    require(manifest["contract_sha256"] == replay.CONTRACT_SHA and
            manifest["numerical_gate"] == {"mean_absolute_nat_max": 0.02,
                                           "max_absolute_nat_max": 0.1,
                                           "all_six_ranks": True,
                                           "suffix_checks": True},
            "Frozen 0.02/0.10 numerical gate differs")
    for name, expected in manifest["natural17_sha256"].items():
        require(replay.file_sha(root / name) == expected, f"NATURAL17 file changed: {name}")
    request = json.loads((root / "action.request.body").read_text())
    response = json.loads((root / "action.response.body").read_text())
    tokenize = json.loads((root / "tokenize.response.body").read_text())
    action_http = json.loads((root / "action.http.json").read_text())
    joined = json.loads((root / "natural_join.json").read_text())
    pre = json.loads((root / "pre_request_attestation.json").read_text())
    post = json.loads((root / "post_request_attestation.json").read_text())
    server = json.loads((root / "server_config.json").read_text())
    prior = json.loads((root / "manifest.json").read_text())
    choice = response["choices"][0]
    natural = joined["result"]
    prompt, output = response["prompt_token_ids"], natural["generated_token_ids"]
    raw, sampling = natural["raw_model_logprobs"], natural["sampling_logprobs"]
    require(prior.get("id") == server.get("experiment_id") == "VLLM30V2NATURAL17"
            and pre.get("unit") == UNIT
            and pre.get("status") == "live_selected_resident_identity_pass"
            and post.get("status") == "all_pp_zero_adapter_join_pass"
            and post.get("all_pp_post_request_unchanged") is True
            and post.get("invocation_id") == pre.get("invocation_id")
            and post.get("pre_request_attestation_sha256") ==
                replay.file_sha(root / "pre_request_attestation.json")
            and post.get("natural_join_sha256") == replay.file_sha(root / "natural_join.json")
            and len(pre.get("workers", [])) == len(post.get("post_request_receipts", [])) == 3
            and pre.get("checkpoint_full_sha256_prior_preflight") == BASE_SHA
            and server.get("adapter_state") == "none_loaded; rank_32_serving_cap_only"
            and "--no-async-scheduling" in server.get("argv", [])
            and server.get("argv", []).count("--logprobs-mode") == 1
            and server["argv"][server["argv"].index("--logprobs-mode") + 1] == "raw_logprobs",
            "Wrong service identity, zero-adapter state or raw capture mode")
    require(action_http.get("status") == 200
            and action_http.get("request_sha256") == replay.file_sha(root / "action.request.body")
            and action_http.get("response_sha256") == replay.file_sha(root / "action.response.body")
            and request.get("model") == "gemma-4-31b-it-qat-w4a16-ct"
            and request.get("n") == 1 and request.get("temperature") == 1
            and request.get("top_p") == 1 and request.get("top_k") == 0
            and request.get("min_p") == 0 and request.get("seed") == 202609281751
            and request.get("logprobs") is True and request.get("return_token_ids") is True
            and request.get("return_tokens_as_token_ids") is True
            and request.get("add_generation_prompt") is True
            and request.get("chat_template_kwargs") is None
            and choice.get("finish_reason") == "tool_calls"
            and natural.get("status") == "complete_neutral_density",
            "Original action request or completion semantics differ")
    require(type(prompt) is list and len(prompt) == 1302
            and type(output) is list and len(output) == 183
            and all(type(x) is int and x >= 0 for x in prompt + output)
            and tokenize.get("tokens") == prompt
            and choice.get("token_ids") == output
            and response.get("usage", {}).get("total_tokens") == 1485
            and natural.get("sampled_token_count") == 183
            and natural.get("terminal_token_id") == output[-1] == 50
            and len(raw) == len(sampling) == len(output)
            and all(type(x) in (int, float) and math.isfinite(x) for x in raw + sampling)
            and raw == sampling,
            "Exact token, terminal-token or finite neutral density contract differs")
    return {"prompt": prompt, "generated": output, "server_scores": raw,
            "action_positions": list(range(1302, 1485)),
            "action_mask": [0] * 1302 + [1] * 183,
            "context": {"roles": ["system", "user"], "preceding_tool_messages": 0,
                        "copied_summary_tokens": 0, "prompt_masked": 1302,
                        "generated_action_scored": 183}}


def run(output_dir: Path) -> None:
    manifest = json.loads(MANIFEST.read_text())
    validate_sources(manifest)
    validate_capture(CAPTURE, manifest)
    require(output_dir.resolve() == OUT.resolve(), "Only the frozen output root is permitted")
    # Reuse the reviewed six-rank root-FSDP scoring, memory gates, all-rank
    # comparison, and no-update result path. This binding is process-local.
    replay.RUN_MANIFEST = MANIFEST
    replay.INPUT = MANIFEST
    replay.CAPTURE_DIR = CAPTURE
    replay.INPUT_SHA = replay.file_sha(MANIFEST)
    replay.ACTION_SHA = manifest["natural17_sha256"]["natural_join.json"]
    replay.validate_code_pins = lambda: validate_sources(manifest)
    replay.validate_capture = lambda: validate_capture(CAPTURE, manifest)
    replay.run(output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    validate_sources(manifest)
    case = validate_capture(CAPTURE, manifest)
    if args.dry_run:
        print(json.dumps({"dry_run": True, "manifest_sha256": replay.file_sha(MANIFEST),
                          "prompt_tokens": len(case["prompt"]),
                          "generated_tokens": len(case["generated"]),
                          "terminal_token_id": case["generated"][-1],
                          "optimizer_step": False}))
    else:
        run(args.output_dir)


if __name__ == "__main__":
    main()
