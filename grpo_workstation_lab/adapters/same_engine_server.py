"""One-call, fail-closed localhost bridge from the #5 agent to resident FSDP.

This is an exact-first-call prototype. It is deliberately not a general
chat/template server. GPU execution requires a separately reviewed lease.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import math
import os
from pathlib import Path
import re
import sys
import time

from qat_train import BASE, ROOT, init_qat_fsdp2_policy
from replay_v3_first import (BASE_SHA, INPUT, INPUT_SHA, UUIDS, file_sha,
                             memory_gate, validate_capture)
from same_engine_generation_probe import (NEUTRAL_SAMPLING, cgroup_zero_swap,
                                          host_headroom_gib, neutral_logprobs,
                                          stop_ids, swap_counter_bytes,
                                          validate_frozen_source_files)

LAB = ROOT / "grpo_workstation_lab"
MODEL = "gemma-4-31b-it-qat-w4a16-ct"
MANIFEST = LAB / "experiments/SAMEENGSERVE0/manifest.json"
MAX_OUTPUT = 256
SEED = 202609281751
TOOL_END = "<|tool_response>"
_TOOL_PATTERN = re.compile(r"(?s)^<\|channel>thought\n(.*?)<channel\|>"
                           r"<\|tool_call>call:bash\{command:<\|\"\|>(.*?)<\|\"\|>\}"
                           r"<tool_call\|><\|tool_response>$")


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def frozen() -> dict:
    require(file_sha(INPUT) == INPUT_SHA, "frozen first input bytes changed")
    case = validate_capture()
    manifest = json.loads(INPUT.read_text())
    require(manifest["policy_condition"] == "zero_adapter" and
            manifest["adapter_sha256"] is None and
            manifest["policy_version"] == "qat-base", "first policy changed")
    return {"ids": case["prompt"], "messages": manifest["messages"],
            "tools": manifest["tools"], "manifest_sha256": INPUT_SHA}


def validate_tokenize(body: dict, case: dict) -> list[int]:
    require(set(body) == {"model", "messages", "tools"} and
            body["model"] == MODEL and body["messages"] == case["messages"] and
            body["tools"] == case["tools"], "only the observed first agent tokenize request is supported")
    return case["ids"]


def validate_chat(body: dict, case: dict) -> None:
    allowed = {"model", "messages", "tools", "n", "stream", "temperature",
               "top_p", "top_k", "min_p", "seed", "max_tokens", "min_tokens",
               "ignore_eos", "frequency_penalty", "presence_penalty",
               "repetition_penalty", "watermarking", "stop", "stop_token_ids",
               "truncate_prompt_tokens", "logprobs", "top_logprobs",
               "return_token_ids", "return_tokens_as_token_ids",
               "include_reasoning", "skip_special_tokens",
               "spaces_between_special_tokens", "parallel_tool_calls",
               "add_generation_prompt", "chat_template_kwargs", "tool_choice"}
    require(set(body).issubset(allowed) and
            body.get("model") == MODEL and body.get("messages") == case["messages"] and
            body.get("tools") == case["tools"] and
            body.get("seed") == SEED and body.get("temperature") == 1 and
            body.get("top_p") == 1 and body.get("top_k", 0) == 0 and
            body.get("min_p", 0) == 0 and body.get("max_tokens") == 1024 and
            body.get("n", 1) == 1 and body.get("stream", False) is False and
            body.get("parallel_tool_calls", True) is True and
            body.get("logprobs") is True and
            body.get("return_token_ids") is True and
            body.get("return_tokens_as_token_ids") is True and
            body.get("top_logprobs", 0) in (0, 1) and
            body.get("min_tokens", 0) == 0 and
            body.get("tool_choice") in (None, "auto") and
            body.get("truncate_prompt_tokens") is None and
            body.get("skip_special_tokens", False) is False and
            body.get("include_reasoning", True) is True and
            body.get("spaces_between_special_tokens", True) is True and
            body.get("frequency_penalty", 0) == 0 and
            body.get("presence_penalty", 0) == 0 and
            body.get("repetition_penalty", 1) == 1 and
            body.get("watermarking", False) is False and
            body.get("ignore_eos", False) is False and
            body.get("stop", []) in ([], None) and
            body.get("stop_token_ids", []) in ([], None) and
            body.get("add_generation_prompt", True) is True and
            body.get("chat_template_kwargs") is None,
            "first agent chat request or neutral controls differ")
    # The harness may ask for 1,024 tokens. This prototype can stop only on a
    # real tool-response EOS within MAX_OUTPUT; a cap cannot forge a tool call.


def parse_bash_action(text: str) -> tuple[str, str]:
    match = _TOOL_PATTERN.fullmatch(text)
    require(match is not None and bool(match.group(2).strip()),
            "generated output lacks a complete original Gemma4 bash tool call")
    return match.group(1), match.group(2)


def format_chat_response(prompt_ids: list[int], generated: list[int],
                         raw_logprobs: list[float], sampling_logprobs: list[float],
                         decoded: str, request_sha: str) -> dict:
    require(1 <= len(generated) == len(raw_logprobs) == len(sampling_logprobs)
            <= MAX_OUTPUT and all(type(token) is int and token >= 0 for token in generated)
            and all(type(score) in (int, float) and math.isfinite(score)
                    for score in raw_logprobs + sampling_logprobs),
            "generated IDs or scores missing")
    reasoning, command = parse_bash_action(decoded)
    tool_id = "chatcmpl-tool-" + digest((request_sha + json.dumps(generated)).encode())[:16]
    return {"id": "chatcmpl-sameeng-" + request_sha[:16], "object": "chat.completion",
            "created": int(time.time()), "model": MODEL,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": None,
                            "reasoning": reasoning, "tool_calls": [{"id": tool_id,
                            "type": "function", "function": {"name": "bash",
                            "arguments": json.dumps({"command": command}, ensure_ascii=False)}}]},
                         "finish_reason": "tool_calls", "token_ids": generated,
                         "logprobs": {"content": [{"token": f"token_id:{token}",
                                      "logprob": score, "bytes": None,
                                      "top_logprobs": [{"token": f"token_id:{token}",
                                                        "logprob": score, "bytes": None}]}
                                      for token, score in
                                      zip(generated, raw_logprobs)]}}],
            "prompt_token_ids": prompt_ids,
            "usage": {"prompt_tokens": len(prompt_ids),
                      "completion_tokens": len(generated),
                      "total_tokens": len(prompt_ids) + len(generated)},
            "sampling_selected_logprobs": sampling_logprobs}


def local_tokenization_diagnostic(case: dict) -> dict:
    """CPU diagnostic only; mismatched local template IDs never replace frozen IDs."""
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    rendered = tokenizer.apply_chat_template(case["messages"], tools=case["tools"],
              add_generation_prompt=True, tokenize=True,
              enable_thinking=True)["input_ids"]
    first = next((i for i, (a, b) in enumerate(zip(rendered, case["ids"])) if a != b),
                 min(len(rendered), len(case["ids"])))
    return {"local_token_count": len(rendered), "frozen_token_count": len(case["ids"]),
            "exact_match": rendered == case["ids"], "first_difference": first,
            "local_tokenizer_config_sha256": file_sha(BASE / "tokenizer_config.json")}


def validate_code_pins() -> dict:
    manifest = json.loads(MANIFEST.read_text())
    pins = manifest.get("code_sha256") or {}
    names = {"grpo_workstation_lab/adapters/same_engine_server.py",
             "grpo_workstation_lab/adapters/same_engine_generation_probe.py",
             "grpo_workstation_lab/adapters/replay_v3_first.py",
             "grpo_workstation_lab/adapters/qat_train.py",
             "grpo_workstation_lab/adapters/qat_full_update.py",
             "grpo_workstation_lab/adapters/qat_load_probe.py",
             "benchmarks/resum_training.py"}
    require(manifest.get("id") == "SAMEENGSERVE0" and set(pins) == names and
            manifest.get("frozen_first_input_sha256") == INPUT_SHA and
            manifest.get("base_sha256") == BASE_SHA and
            manifest.get("neutral_sampling") == NEUTRAL_SAMPLING and
            manifest.get("layer_mask_semantics_verified") is False and
            manifest.get("train_eval_score_parity_verified") is False and
            manifest.get("qualified_for_optimizer") is False,
            "same-engine server manifest differs")
    for name, expected in pins.items():
        require(file_sha(ROOT / name) == expected, f"same-engine server source changed: {name}")
    return manifest


class OneCallServer(HTTPServer):
    allow_reuse_address = False

    def __init__(self, address, case: dict, generate, artifact: Path):
        super().__init__(address, OneCallHandler)
        self.case = case
        self.generate = generate
        self.artifact = artifact
        self.served = False
        self.attempted = False
        self.tokenized = False


class OneCallHandler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_POST(self):
        server: OneCallServer = self.server
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > 2_000_000 or server.attempted:
            self.send_error(400)
            return
        raw = self.rfile.read(length)
        try:
            body = json.loads(raw)
            require(isinstance(body, dict), "JSON object required")
            if self.path == "/tokenize":
                require(not server.tokenized, "one exact tokenize request only")
                ids = validate_tokenize(body, server.case)
                result = {"count": len(ids), "tokens": ids, "max_model_len": 65536}
                server.tokenized = True
            elif self.path == "/v1/chat/completions":
                server.attempted = True
                require(server.tokenized, "exact /tokenize must precede chat")
                validate_chat(body, server.case)
                with (server.artifact / "chat.request.body").open("xb") as stream:
                    stream.write(raw)
                request_sha = digest(raw)
                with (server.artifact / "call_freeze.json").open("x") as stream:
                    json.dump({"status": "frozen_before_own_sampling",
                               "request_sha256": request_sha,
                               "prompt_token_ids": server.case["ids"],
                               "input_manifest_sha256": INPUT_SHA,
                               "server_manifest_sha256": file_sha(MANIFEST),
                               "worker_identity_sha256": file_sha(
                                   server.artifact / "worker_identity.json"),
                               "frozen_utc": now()}, stream, indent=2)
                    stream.write("\n")
                print(json.dumps({"event": "call_frozen",
                                  "sha256": file_sha(server.artifact / "call_freeze.json")}),
                      flush=True)
                generated, scores, sampled, decoded = server.generate(server.case["ids"])
                result = format_chat_response(server.case["ids"], generated, scores,
                                              sampled, decoded, request_sha)
                server.served = True
                with (server.artifact / "chat.trace.json").open("x") as stream:
                    json.dump({"schema_version": 1, "request_sha256": request_sha,
                               "input_manifest_sha256": INPUT_SHA,
                               "generated_token_ids": generated,
                               "raw_model_logprobs": scores,
                               "sampling_distribution_logprobs": sampled,
                               "decoded_output": decoded,
                               "response": result, "finished_utc": now()}, stream, indent=2)
                    stream.write("\n")
            else:
                self.send_error(404)
                return
            encoded = json.dumps(result, ensure_ascii=False).encode()
            if self.path == "/tokenize":
                with (server.artifact / "tokenize.request.body").open("xb") as stream:
                    stream.write(raw)
                with (server.artifact / "tokenize.response.body").open("xb") as stream:
                    stream.write(encoded)
            else:
                with (server.artifact / "chat.response.body").open("xb") as stream:
                    stream.write(encoded)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            if server.attempted:
                with (server.artifact / "failure.json").open("x") as stream:
                    json.dump({"error_type": type(exc).__name__, "message": str(exc),
                               "failed_utc": now()}, stream, indent=2)
                    stream.write("\n")
            self.send_error(422, str(exc))


def _generation_gate(dist, step: int, start: float) -> None:
    local = {"step": step, "elapsed": time.monotonic() - start,
             "host_available_gib": host_headroom_gib(),
             "swap_bytes": swap_counter_bytes()}
    rows = [None] * 6
    dist.all_gather_object(rows, local)
    require(all(row["step"] == step and row["elapsed"] < 1700 and
                row["host_available_gib"] >= 40 and row["swap_bytes"] == 0
                for row in rows), "coordinated one-call generation resource gate failed")


def rank_behavior_comparison(rows: list[dict]) -> dict:
    require(len(rows) == 6 and sorted(row["rank"] for row in rows) == list(range(6)),
            "six rank score records required")
    baseline = rows[0]["raw"]
    require(bool(baseline) and all(row["ids"] == rows[0]["ids"] and
            len(row["raw"]) == len(baseline) and
            all(type(x) in (int, float) and math.isfinite(x) for x in row["raw"])
            for row in rows), "rank IDs or raw scores differ")
    per_rank = []
    for row in rows:
        absolute = [abs(a - b) for a, b in zip(baseline, row["raw"])]
        mean, maximum = sum(absolute) / len(absolute), max(absolute)
        per_rank.append({"rank": row["rank"], "mean_absolute_nats": mean,
                         "max_absolute_nats": maximum,
                         "within_limits": mean <= .02 and maximum <= .10})
    return {"per_rank": per_rank,
            "all_six_within_limits": all(row["within_limits"] for row in per_rank)}


def _generate_all(policy, dist, torch, rank: int, prompt_ids: list[int],
                  eos_ids: set[int], start: float) -> tuple:
    ids = torch.tensor(prompt_ids, dtype=torch.long, device="cuda")
    generator = torch.Generator(device="cuda").manual_seed(SEED) if rank == 0 else None
    generated, raw_scores, sample_scores = [], [], []
    with torch.no_grad():
        for step in range(MAX_OUTPUT):
            _generation_gate(dist, step, start)
            values = neutral_logprobs(policy, ids)
            probabilities = values.exp()
            selected = [None]
            if rank == 0:
                selected[0] = int(torch.multinomial(probabilities, 1,
                                                   generator=generator).item())
            dist.broadcast_object_list(selected, src=0)
            token = selected[0]
            require(type(token) is int and 0 <= token < values.numel(),
                    "broadcast sampled ID invalid")
            raw = float(values[token].item())
            require(math.isfinite(raw), "raw sampled model logprob nonfinite")
            generated.append(token)
            raw_scores.append(raw)
            # torch.multinomial normalizes the supplied FP32 weights; record
            # that distribution separately from the pre-transform model score.
            sampled = math.log(float((probabilities[token] /
                                      probabilities.sum()).item()))
            require(math.isfinite(sampled), "sampling logprob nonfinite")
            sample_scores.append(sampled)
            ids = torch.cat((ids, torch.tensor([token], dtype=torch.long,
                                               device="cuda")))
            del values, probabilities
            torch.cuda.empty_cache()
            memory_gate(dist, torch, rank, f"after_decode_{step + 1}", 4.0)
            if token in eos_ids:
                break
    _generation_gate(dist, len(generated), start)
    local = {"rank": rank, "ids": generated, "raw": raw_scores,
             "sample": sample_scores}
    rows = [None] * 6
    dist.all_gather_object(rows, local)
    return generated, raw_scores, sample_scores, rows


def serve_with_idle_heartbeats(server, dist, start: float,
                               clock=time.monotonic) -> None:
    """Keep workers out of an unmatched NCCL broadcast while HTTP is idle."""
    server.timeout = 1
    while not server.attempted and clock() - start < 1700:
        server.handle_request()
        if not server.attempted:
            dist.broadcast_object_list([{"op": "heartbeat"}], src=0)


def worker_command_loop(dist, policy, torch, rank: int, prompt_ids: list[int],
                        eos_ids: set[int], start: float) -> None:
    while True:
        command = [None]
        dist.broadcast_object_list(command, src=0)
        op = command[0].get("op")
        if op == "heartbeat":
            require(set(command[0]) == {"op"}, "heartbeat command differs")
            continue
        if op == "stop":
            require(set(command[0]) == {"op"}, "stop command differs")
            break
        require(op == "generate" and command[0].get("prompt") == prompt_ids and
                set(command[0]) == {"op", "prompt"},
                "rank command or prompt differs")
        _generate_all(policy, dist, torch, rank, prompt_ids, eos_ids, start)


def run(args: argparse.Namespace) -> None:
    require(os.environ.get("QAT_LAB_GPU_LEASE") == "1" and
            os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID" and
            os.environ.get("CUDA_VISIBLE_DEVICES") == "0,1,2,3,4,5",
            "reviewed six-GPU PCI-ordered lease required")
    import torch
    import torch.distributed as dist
    sys.path.insert(0, str(ROOT / "benchmarks"))
    import resum_training as resum
    from qat_full_update import verify_rank_device_identity
    from qat_load_probe import model_counts

    rank = int(os.environ["LOCAL_RANK"])
    require(rank in range(6), "six ranks required")
    identity = verify_rank_device_identity(rank)
    stat = Path("/proc/self/stat").read_text()
    identity = {**identity, "pid": os.getpid(),
                "process_start_ticks": int(stat.rsplit(") ", 1)[1].split()[19])}
    require(identity["gpu_uuid"] == UUIDS[rank], "GPU UUID differs")
    torch.cuda.set_device(rank)
    total_gib = torch.cuda.get_device_properties(rank).total_memory / 2**30
    peak = 23.0 if rank in (0, 1, 5) else 21.0
    cap = 22.0 if rank in (0, 1, 5) else 20.0
    require(peak + 2.0 <= total_gib, "physical VRAM reserve infeasible")
    torch.cuda.set_per_process_memory_fraction(cap / total_gib, rank)
    dist.init_process_group("nccl")
    start = time.monotonic()
    try:
        require(dist.get_world_size() == 6, "six ranks required")
        payload = [None]
        if rank == 0:
            try:
                validate_code_pins()
                validate_frozen_source_files()
                case = frozen()
                eos = stop_ids()
                require(file_sha(BASE / "model.safetensors") == BASE_SHA,
                        "exact packed QAT base differs")
                require(host_headroom_gib() >= 160, "host RAM headroom low")
                cgroup_zero_swap()
                args.artifact_dir.mkdir(parents=True, exist_ok=False)
                with (args.artifact_dir / "pre_action.json").open("x") as stream:
                    json.dump({"status": "frozen_before_own_sampling",
                               "input_manifest_sha256": INPUT_SHA,
                               "server_manifest_sha256": file_sha(MANIFEST),
                               "base_sha256": BASE_SHA, "seed": SEED,
                               "policy_condition": "zero_adapter",
                               "prompt_token_ids": case["ids"],
                               "messages": case["messages"], "tools": case["tools"],
                               "sampling": NEUTRAL_SAMPLING,
                               "layer_mask_semantics_verified": False,
                               "train_eval_score_parity_verified": False,
                               "qualified_for_optimizer": False,
                               "local_tokenization_diagnostic":
                               local_tokenization_diagnostic(case),
                               "frozen_utc": now()}, stream, indent=2)
                    stream.write("\n")
                payload[0] = {"case": case, "eos_ids": sorted(eos)}
            except Exception as exc:
                payload[0] = {"error": f"{type(exc).__name__}: {exc}"}
        dist.broadcast_object_list(payload, src=0)
        require("error" not in payload[0], str(payload[0].get("error")))
        memory_gate(dist, torch, rank, "before_load", 22.0)
        policy = resum.make_policy(BASE, rank=32, alpha=64, attention_backend="sdpa")
        require(policy.config.final_logit_softcapping == 30, "softcap differs")
        policy, _ = init_qat_fsdp2_policy(policy, BASE)
        policy.eval()
        counts = model_counts(policy)
        require(counts["frozen_base_parameters"] == 30697345280 and
                counts["lora_parameters"] == 43827200 and
                counts["lora_tensor_count"] == 220 and
                policy.lm_head.weight is policy.text_model.embed_tokens.weight,
                "rank32 q/v policy differs")
        lora_b = [p for name, p in policy.named_parameters()
                  if name.endswith("lora_B.weight")]
        require(len(lora_b) == 110 and all(torch.count_nonzero(
                p.to_local() if hasattr(p, "to_local") else p).item() == 0
                for p in lora_b), "zero-adapter state differs")
        memory_gate(dist, torch, rank, "before_request", 6.0)
        identities = [None] * 6
        dist.all_gather_object(identities, identity)
        require(sorted(item["physical_index"] for item in identities) == list(range(6))
                and all(item["gpu_uuid"] == UUIDS[item["physical_index"]]
                        for item in identities), "six-rank worker identity differs")
        if rank == 0:
            with (args.artifact_dir / "worker_identity.json").open("x") as stream:
                json.dump({"ranks": identities, "captured_utc": now()}, stream, indent=2)
                stream.write("\n")
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(BASE, local_files_only=True)

            def generate(prompt_ids):
                command = [{"op": "generate", "prompt": prompt_ids}]
                dist.broadcast_object_list(command, src=0)
                ids, raw, sampled, rows = _generate_all(policy, dist, torch, rank,
                    prompt_ids, set(payload[0]["eos_ids"]), start)
                with (args.artifact_dir / "rank_scores.json").open("x") as stream:
                    json.dump(rows, stream, indent=2)
                    stream.write("\n")
                decoded = tokenizer.decode(ids, skip_special_tokens=False)
                with (args.artifact_dir / "generation_trace.json").open("x") as stream:
                    json.dump({"generated_token_ids": ids,
                               "raw_model_logprobs": raw,
                               "sampling_distribution_logprobs": sampled,
                               "decoded_output": decoded,
                               "finish_token_id": ids[-1]}, stream, indent=2)
                    stream.write("\n")
                comparison = rank_behavior_comparison(rows)
                with (args.artifact_dir / "rank_comparison.json").open("x") as stream:
                    json.dump(comparison, stream, indent=2)
                    stream.write("\n")
                require(comparison["all_six_within_limits"],
                        "rank0 behavior raw scores differ from another rank")
                return ids, raw, sampled, decoded

            server = OneCallServer(("127.0.0.1", args.port), payload[0]["case"],
                                   generate, args.artifact_dir)
            try:
                serve_with_idle_heartbeats(server, dist, start)
                require(server.served, "one-call server stopped without a valid bash action")
            finally:
                server.server_close()
                dist.broadcast_object_list([{"op": "stop"}], src=0)
        else:
            worker_command_loop(dist, policy, torch, rank,
                                payload[0]["case"]["ids"],
                                set(payload[0]["eos_ids"]), start)
    finally:
        dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8023)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
