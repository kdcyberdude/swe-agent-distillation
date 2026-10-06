"""Opt-in HF-to-vLLM logprob gate for an exported ReSum adapter.

Capture the HF side from an already materialized trained policy with
``write_hf_capture``. Then run ``check`` against an already running vLLM server.
This module never loads the 31B model or starts a server itself.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

from resum_training import base_checkpoint_sha256, selected_logprobs, verify_adapter_manifest


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def adapter_tensor_sha256(path: Path) -> str:
    from safetensors import safe_open

    digest = hashlib.sha256()
    with safe_open(path, framework="pt", device="cpu") as reader:
        for name in sorted(reader.keys()):
            digest.update(name.encode())
            digest.update(reader.get_tensor(name).contiguous().numpy().tobytes())
    return digest.hexdigest()


def provenance(base: Path, adapter: Path, server_config: Path | None = None,
               *, known_base_sha256: str | None = None) -> dict:
    state = json.loads((adapter / "training_state.json").read_text())
    config = json.loads((adapter / "adapter_config.json").read_text())
    manifest = json.loads((adapter / "adapter_manifest.json").read_text())
    digest = known_base_sha256 if known_base_sha256 is not None else base_checkpoint_sha256(base)
    if (state.get("base_model") != "gemma-4-31b-it" or state.get("base_precision") != "bf16"
            or state.get("base_checkpoint_sha256") != digest):
        raise ValueError("Training state does not match the BF16 base checkpoint digest")
    adapter_sha = state.get("adapter_sha256")
    if not isinstance(adapter_sha, str) or len(adapter_sha) != 64:
        raise ValueError("Missing adapter tensor SHA256")
    verify_adapter_manifest(adapter, adapter_sha)
    if adapter_tensor_sha256(adapter / "adapter_model.safetensors") != adapter_sha:
        raise ValueError("Adapter tensor contents differ from training SHA256")
    if (state.get("rank"), state.get("alpha"), config.get("r"), config.get("lora_alpha")) != (32, 64, 32, 64):
        raise ValueError("Expected rank-32 alpha-64 adapter")
    if Path(config.get("base_model_name_or_path", "")).resolve() != base.resolve():
        raise ValueError("Adapter config references another base checkpoint")
    result = {"base_checkpoint_sha256": digest, "adapter_sha256": adapter_sha,
              "adapter_file_sha256": manifest["safetensors_file_sha256"]}
    if server_config is not None:
        served = json.loads(server_config.read_text())
        argv = served.get("argv", [])
        if Path(served.get("model_path", "")).resolve() != base.resolve():
            raise ValueError("Server config references another base checkpoint")
        if "--enable-lora" not in argv or "--lora-modules" not in argv:
            raise ValueError("Server config does not enable LoRA")
        if "--max-lora-rank" not in argv or int(argv[argv.index("--max-lora-rank") + 1]) < 32:
            raise ValueError("Server config disallows rank-32 LoRA")
        result["server_config_sha256"] = file_sha256(server_config)
    return result


def write_hf_capture(policy, *, base: Path, adapter: Path, input_ids: list[int],
                     positions: list[int], output: Path, source: dict | None = None,
                     distributed: bool = False,
                     known_base_sha256: str | None = None) -> None:
    """Call inside the trained HF process, after its adapter reload check.

    ``positions`` are 1-based-in-sequence target indices: hidden[p-1] scores
    input_ids[p]. The caller supplies the live trained policy and its device.
    """
    import torch
    import torch.distributed as dist

    if not input_ids or any(type(x) is not int or x < 0 for x in input_ids):
        raise ValueError("input_ids must be nonnegative integer token IDs")
    if not positions or any(type(p) is not int or p <= 0 or p >= len(input_ids)
                            for p in positions) or len(set(positions)) != len(positions):
        raise ValueError("positions must be unique valid next-token indices")
    if distributed:
        if not dist.is_initialized():
            raise ValueError("Distributed HF capture requires an initialized process group")
        samples = [None] * dist.get_world_size()
        dist.all_gather_object(samples, (input_ids, positions, source))
        if any(sample != samples[0] for sample in samples):
            raise ValueError("HF capture tokens or source differ across FSDP ranks")
    device = policy.lm_head.weight.device
    if device.type != "cuda":
        raise ValueError("HF capture requires the CUDA-resident tied LM head")
    ids = torch.tensor(input_ids, dtype=torch.long, device=device)
    was_training = policy.training
    policy.eval()
    try:
        with torch.no_grad():
            hidden = policy(ids.unsqueeze(0)).squeeze(0)
            values = selected_logprobs(hidden, policy.lm_head, ids,
                                       torch.tensor(positions, dtype=torch.long, device=device),
                                       chunk_size=8,
                                       softcap=policy.config.final_logit_softcapping)
    finally:
        policy.train(was_training)
    error = None
    if not distributed or dist.get_rank() == 0:
        try:
            record = {**provenance(base, adapter, known_base_sha256=known_base_sha256),
                      "input_ids": input_ids,
                      "positions": positions, "hf_logprobs": values.float().cpu().tolist(),
                      "hf_dtype": str(next(policy.text_model.parameters()).dtype),
                      "captured_at": datetime.now(timezone.utc).isoformat()}
            if source is not None:
                record["source"] = source
            if record["hf_dtype"] != "torch.bfloat16":
                raise ValueError("HF base policy must be BF16")
            output.write_text(json.dumps(record, indent=2) + "\n")
        except Exception as exc:
            if not distributed:
                raise
            error = str(exc)
    if distributed:
        status = [error]
        dist.broadcast_object_list(status, src=0)
        error = status[0]
    if error is not None:
        raise RuntimeError(f"HF capture failed: {error}")


def training_segment_capture(rollouts) -> tuple[list[int], list[int], dict]:
    """Choose the same bounded, real rollout prefix on every training rank."""
    rollout, segment = min(
        ((rollout, segment) for rollout in rollouts for segment in rollout.segments),
        key=lambda pair: (len(pair[1].input_ids), pair[0].task_id,
                          pair[0].rollout_id, pair[1].resum_segment_index))
    input_ids = list(segment.input_ids[:128])
    if len(input_ids) < 2:
        raise ValueError("HF capture needs at least two tokens from a real segment")
    positions = [p for p in (1, 2, 4, 8, 16, 32, 64, 127) if p < len(input_ids)]
    source = {"task_id": rollout.task_id, "rollout_id": rollout.rollout_id,
              "resum_segment_index": segment.resum_segment_index,
              "segment_tokens": len(segment.input_ids), "captured_prefix_tokens": len(input_ids)}
    return input_ids, positions, source


def validate_capture(capture: dict, identity: dict) -> tuple[list[int], list[int], list[float]]:
    for key in ("base_checkpoint_sha256", "adapter_sha256", "adapter_file_sha256"):
        if capture.get(key) != identity[key]:
            raise ValueError(f"HF capture {key} differs from checked files")
    ids, positions, values = (capture.get(key) for key in
                              ("input_ids", "positions", "hf_logprobs"))
    if (not isinstance(ids, list) or len(ids) < 2 or
            any(type(x) is not int or x < 0 for x in ids)):
        raise ValueError("Invalid captured token IDs")
    if (not isinstance(positions, list) or not positions or
            any(type(p) is not int or p <= 0 or p >= len(ids) for p in positions)
            or len(set(positions)) != len(positions)):
        raise ValueError("Invalid captured positions")
    if (not isinstance(values, list) or len(values) != len(positions) or
            any(type(v) not in (float, int) or not math.isfinite(v) for v in values)):
        raise ValueError("Invalid captured HF logprobs")
    if capture.get("hf_dtype") != "torch.bfloat16":
        raise ValueError("HF capture is not BF16")
    return ids, positions, values


def parse_vllm(response: dict, *, alias: str, ids: list[int], positions: list[int]) -> list[float]:
    if response.get("model") != alias or len(response.get("choices", [])) != 1:
        raise ValueError("vLLM response used a different model alias")
    choice = response["choices"][0]
    if choice.get("prompt_token_ids") != ids:
        raise ValueError("vLLM did not score the exact prompt token IDs")
    generated = choice.get("token_ids")
    if (not isinstance(generated, list) or len(generated) > 1 or
            any(type(token) is not int or token < 0 for token in generated)):
        raise ValueError("vLLM returned more than one generated token or invalid token IDs")
    logs = (choice.get("logprobs") or {}).get("token_logprobs")
    if not isinstance(logs, list) or len(logs) != len(ids):
        raise ValueError("vLLM did not return one prompt logprob per token")
    values = [logs[p] for p in positions]
    if any(type(v) not in (float, int) or not math.isfinite(v) for v in values):
        raise ValueError("vLLM selected logprobs are missing or nonfinite")
    return values


def check(*, base: Path, adapter: Path, server_config: Path, capture_path: Path,
          base_url: str, alias: str, output: Path, mean_limit: float,
          max_limit: float) -> dict:
    if not alias or alias == "gemma-4-31b-it" or mean_limit < 0 or max_limit < 0:
        raise ValueError("Provide a distinct adapter alias and nonnegative tolerances")
    identity = provenance(base, adapter, server_config)
    served = json.loads(server_config.read_text())
    argv = served["argv"]
    modules = argv[argv.index("--lora-modules") + 1:]
    if not any(module.startswith(f"{alias}=") and
               Path(module.split("=", 1)[1]).resolve() == adapter.resolve()
               for module in modules):
        raise ValueError("Server config does not serve this adapter under the requested alias")
    if "--served-model-name" not in argv or argv[argv.index("--served-model-name") + 1] != "gemma-4-31b-it":
        raise ValueError("Server config has a different base model name")
    capture = json.loads(capture_path.read_text())
    ids, positions, hf = validate_capture(capture, identity)
    url = base_url.rstrip("/")
    if not url.endswith("/v1"):
        url += "/v1"
    with urlopen(url + "/models", timeout=10) as stream:
        models = json.load(stream)
    if alias not in {item.get("id") for item in models.get("data", [])}:
        raise ValueError("Requested adapter alias is absent from vLLM")
    payload = {"model": alias, "prompt": ids, "max_tokens": 0, "echo": True,
               "logprobs": 1, "prompt_logprobs": 1, "temperature": 0,
               "add_special_tokens": False, "return_token_ids": True,
               "return_tokens_as_token_ids": True}
    request = Request(url + "/completions", json.dumps(payload).encode(),
                      {"Content-Type": "application/json"})
    with urlopen(request, timeout=120) as stream:
        response = json.load(stream)
    vllm = parse_vllm(response, alias=alias, ids=ids, positions=positions)
    errors = [abs(a - b) for a, b in zip(hf, vllm)]
    mean_error = sum(errors) / len(errors)
    max_error = max(errors)
    result = {**identity, "capture_sha256": file_sha256(capture_path),
              "vllm_response_id": response.get("id"), "vllm_model": response.get("model"),
              "extra_generated_token_ids": response["choices"][0]["token_ids"],
              "base_url": url, "alias": alias, "input_ids": ids, "positions": positions,
              "hf_logprobs": hf, "vllm_logprobs": vllm,
              "absolute_errors": errors, "mean_absolute_error": mean_error,
              "max_absolute_error": max_error, "mean_limit": mean_limit,
              "max_limit": max_limit,
              "passed": mean_error <= mean_limit and max_error <= max_limit,
              "checked_at": datetime.now(timezone.utc).isoformat()}
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--server-config", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--alias", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mean-limit", type=float, required=True)
    parser.add_argument("--max-limit", type=float, required=True)
    args = parser.parse_args()
    result = check(base=args.base, adapter=args.adapter, server_config=args.server_config,
                   capture_path=args.capture, base_url=args.base_url, alias=args.alias,
                   output=args.output, mean_limit=args.mean_limit, max_limit=args.max_limit)
    print(json.dumps({"passed": result["passed"],
                      "mean_absolute_error": result["mean_absolute_error"],
                      "max_absolute_error": result["max_absolute_error"],
                      "artifact": str(args.output)}))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
