"""Read-only, three-position #129 vLLM prompt-logprob replay.

Run only after the collector is idle. This sends three inference requests but
never edits the saved rollout or server. Output is a small JSON report on stdout.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE_ROOT = (ROOT / "benchmarks/results/resum/training_collection_rich_4079"
                       / "base-rich-4079/rich_4079")
# (seed, call segment_index, action position, exact rollout_id)
TARGETS = (
    (44, 0, 1157, "rich_4079/2026-09-28T04:48:56.168048+00:00"),
    (42, 35, 23127, "rich_4079/2026-09-28T04:33:00.142720+00:00"),
    (42, 40, 2475, "rich_4079/2026-09-28T04:33:00.142720+00:00"),
)
MAX_PROMPT_TOKENS = 32767  # Leave exactly one slot for max_tokens=1.
MAX_RESPONSE_BYTES = 8 * 1024 * 1024


def load_targets(source_root: Path) -> list[dict]:
    result = []
    for seed, segment, position, rollout_id in TARGETS:
        path = source_root / f"seed_{seed}" / "training_calls.jsonl"
        matches = []
        with path.open() as stream:
            for line in stream:
                call = json.loads(line)
                if call.get("segment_index") == segment:
                    matches.append(call)
        if len(matches) != 1:
            raise ValueError(f"Expected one seed {seed} segment {segment} call")
        call = matches[0]
        prompt, completion, old = (call.get(k) for k in
                                   ("prompt_token_ids", "completion_token_ids", "selected_logprobs"))
        if (call.get("task_id") != "rich_4079" or call.get("rollout_id") != rollout_id
                or call.get("policy_precision") != "bf16"
                or call.get("served_model") != "gemma-4-31b-it"
                or call.get("request_kind") != "agent"
                or call.get("sampling", {}).get("temperature") != 1
                or call.get("sampling", {}).get("top_p") != 1
                or not isinstance(prompt, list) or not isinstance(completion, list)
                or not isinstance(old, list) or len(old) != len(completion)
                or any(type(token) is not int or token < 0 for token in prompt + completion)):
            raise ValueError(f"Invalid saved call in segment {segment}")
        offset = position - len(prompt)
        if offset < 0 or offset >= len(completion):
            raise ValueError(f"Position {position} is outside segment {segment}'s completion")
        ids = prompt + completion[:offset + 1]
        if len(ids) != position + 1 or len(ids) > MAX_PROMPT_TOKENS:
            raise ValueError(f"Position {position} exceeds replay bounds")
        old_logprob = old[offset]
        if type(old_logprob) not in (float, int) or not math.isfinite(old_logprob):
            raise ValueError(f"Invalid saved logprob at {position}")
        result.append({"seed": seed, "rollout_id": rollout_id,
                       "segment_index": segment, "position": position,
                       "token_id": ids[-1], "prompt_ids": ids,
                       "old_sampled_logprob": old_logprob})
    return result


def request_body(ids: list[int], model: str) -> dict:
    if len(ids) < 2 or len(ids) > MAX_PROMPT_TOKENS:
        raise ValueError("Prompt is outside replay bounds")
    return {"model": model, "prompt": ids, "max_tokens": 1, "echo": True,
            "logprobs": 0, "prompt_logprobs": 0, "temperature": 1,
            "top_p": 1, "top_k": 0, "add_special_tokens": False,
            "return_token_ids": True, "return_tokens_as_token_ids": True}


def parse_response(response: dict, ids: list[int], position: int, model: str) -> float:
    if response.get("model") != model or len(response.get("choices", [])) != 1:
        raise ValueError("Replay model or choice count changed")
    choice = response["choices"][0]
    if choice.get("prompt_token_ids") != ids:
        raise ValueError("vLLM did not echo the exact saved prompt token IDs")
    generated = choice.get("token_ids")
    if not isinstance(generated, list) or len(generated) > 1:
        raise ValueError("Unexpected generated token count")
    usage = response.get("usage") or {}
    if usage.get("prompt_tokens") != len(ids):
        raise ValueError("vLLM prompt token count changed")
    logs = (choice.get("logprobs") or {}).get("token_logprobs")
    if not isinstance(logs, list) or len(logs) not in (len(ids), len(ids) + 1):
        raise ValueError("Unexpected prompt logprob length")
    value = logs[position]
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError(f"Missing or nonfinite prompt logprob at {position}")
    return value


def replay_one(target: dict, *, url: str, model: str) -> float:
    ids = target["prompt_ids"]
    body = json.dumps(request_body(ids, model)).encode()
    request = Request(url, body, {"Content-Type": "application/json"}, method="POST")
    with urlopen(request, timeout=120) as stream:
        data = stream.read(MAX_RESPONSE_BYTES + 1)
    if len(data) > MAX_RESPONSE_BYTES:
        raise ValueError("vLLM response exceeded 8 MiB bound")
    return parse_response(json.loads(data), ids, target["position"], model)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--url", default="http://127.0.0.1:8020/v1/completions")
    parser.add_argument("--model", default="gemma-4-31b-it")
    args = parser.parse_args()
    if args.url != "http://127.0.0.1:8020/v1/completions":
        parser.error("This diagnostic is pinned to the local BF16 8020 server")
    if args.model != "gemma-4-31b-it":
        parser.error("This diagnostic is pinned to the BF16 base alias")
    rows = []
    for target in load_targets(args.source_root):
        replayed = replay_one(target, url=args.url, model=args.model)
        rows.append({key: value for key, value in target.items() if key != "prompt_ids"}
                    | {"replayed_prompt_logprob": replayed,
                       "replay_minus_old": replayed - target["old_sampled_logprob"],
                       "prompt_tokens": len(target["prompt_ids"])})
    print(json.dumps({"task_number": 129, "instance_id": "rich_4079",
                      "source_root": str(args.source_root), "server": args.url,
                      "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
