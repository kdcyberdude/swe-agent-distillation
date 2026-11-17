"""Turn admitted episodes into assistant-only Gemma SFT windows under 32k.

Run with the installed Transformers environment that contains the local Gemma
tokenizer. Each output row has a full `messages` conversation and `loss_start`,
the exact first token of the final assistant turn. All earlier tokens must be
masked in SFT. The target harness is mini-SWE-agent's bash tool protocol.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from transformers import AutoTokenizer

from admission import load_protected, rejection_reason, write_jsonl


def chosen_assistant_indexes(messages: list[dict], samples: int = 5) -> list[int]:
    indexes = [i for i, message in enumerate(messages) if message["role"] == "assistant"]
    if not indexes:
        return []
    if samples <= 0:
        raise ValueError("samples must be positive")
    positions = {round((len(indexes) - 1) * position / max(samples - 1, 1))
                 for position in range(samples)}
    return [indexes[position] for position in sorted(positions)]


def make_window(tokenizer, episode: dict, target_index: int, max_tokens: int, *,
                template_kwargs: dict | None = None, allow_history_drop: bool = True,
                align_inference_prefix: bool = False) -> dict | None:
    messages = episode["messages"]
    if len(messages) < 3 or [m["role"] for m in messages[:2]] != ["system", "user"]:
        return None
    if messages[target_index]["role"] != "assistant":
        return None
    initial_end = next((i for i, message in enumerate(messages) if message["role"] == "assistant"), len(messages))
    start = initial_end
    while True:
        context = messages[:initial_end] + messages[start:target_index]
        full = context + [messages[target_index]]
        full_text = tokenizer.apply_chat_template(full, tokenize=False, add_generation_prompt=False,
                                                  **(template_kwargs or {}))
        full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
        if len(full_ids) <= max_tokens:
            # Gemma's template forward-scans for a following assistant turn, so
            # rendering context alone can differ at the prior tool boundary.
            sentinel = "SFT_TARGET_START_" + episode["source"]["record_id"].replace("-", "")
            dummy = context + [{"role": "assistant", "content": sentinel}]
            dummy_text = tokenizer.apply_chat_template(dummy, tokenize=False, add_generation_prompt=False,
                                                       **(template_kwargs or {}))
            if dummy_text.count(sentinel) != 1:
                return None
            prefix_text = dummy_text[:dummy_text.index(sentinel)]
            if not full_text.startswith(prefix_text):
                return None
            if align_inference_prefix:
                continuation = full_text[len(prefix_text):]
                prefix_text = tokenizer.apply_chat_template(context, tokenize=False,
                    add_generation_prompt=True, **(template_kwargs or {}))
                # Native Gemma tool continuation opens thought at inference.
                # Close an empty channel; teacher reasoning remains excluded.
                if prefix_text.endswith('<|channel>thought\n'):
                    continuation = '<channel|>' + continuation
                full_text = prefix_text + continuation
                full_ids = tokenizer(full_text, add_special_tokens=False)['input_ids']
                if len(full_ids) > max_tokens:
                    return None
            prefix_ids = tokenizer(prefix_text, add_special_tokens=False)["input_ids"]
            if full_ids[:len(prefix_ids)] != prefix_ids or len(full_ids) == len(prefix_ids):
                return None
            result = {"source": episode["source"], "axes": episode["axes"],
                    "messages": full, "target_turn_index": target_index,
                    "loss_start": len(prefix_ids), "token_count": len(full_ids),
                    "target_tokens": len(full_ids) - len(prefix_ids),
                    "history_messages_dropped": start - initial_end}
            if align_inference_prefix:
                result['rendered_text'] = full_text
            return result
        if not allow_history_drop or start >= target_index:
            return None
        # A source episode alternates assistant action and tool observation.
        # Drop one complete older action/observation pair at a time.
        if start + 1 >= target_index or messages[start]["role"] != "assistant" or messages[start + 1]["role"] != "tool":
            return None
        start += 2


def build_windows(input_path: Path, tokenizer, max_tokens: int,
                  samples: int = 5) -> tuple[list[dict], dict]:
    protected = load_protected()
    windows: list[dict] = []
    skipped: Counter[str] = Counter()
    episodes = 0
    for line in input_path.open():
        if not line.strip():
            continue
        episode = json.loads(line)
        episodes += 1
        reason = rejection_reason(episode, protected)
        if reason:
            raise ValueError(f"Episode {episodes} rejected by holdout gate: {reason}")
        for target_index in chosen_assistant_indexes(episode["messages"], samples):
            window = make_window(tokenizer, episode, target_index, max_tokens)
            if window is None:
                skipped["invalid_or_oversize_window"] += 1
                continue
            windows.append(window)
    report = {"input_episodes": episodes, "windows_per_episode_target": samples,
              "windows": len(windows),
              "skipped": dict(skipped),
              "target_tokens": sum(row["target_tokens"] for row in windows),
              "windows_with_history_dropped": sum(row["history_messages_dropped"] > 0 for row in windows),
              "max_token_count": max((row["token_count"] for row in windows), default=0),
              "families": dict(sorted(Counter(row["axes"]["family"] for row in windows).items()))}
    return windows, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, default=Path("models/gemma-4-31b-it"))
    parser.add_argument("--max-tokens", type=int, default=32256)
    parser.add_argument("--windows-per-episode", type=int, default=5)
    args = parser.parse_args()
    if args.max_tokens <= 0 or args.windows_per_episode <= 0 or len({p.resolve() for p in (args.input, args.output, args.report)}) != 3:
        parser.error("Invalid max tokens, windows per episode, or overlapping input/output paths")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    windows, report = build_windows(args.input, tokenizer, args.max_tokens, args.windows_per_episode)
    write_jsonl(args.output, windows)
    report.update({"input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
                   "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
                   "tokenizer_config_sha256": hashlib.sha256((args.tokenizer / "tokenizer_config.json").read_bytes()).hexdigest(),
                   "max_tokens": args.max_tokens})
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"output": str(args.output.resolve()), "windows": report["windows"],
                      "skipped": report["skipped"], "max_token_count": report["max_token_count"]}))


if __name__ == "__main__":
    main()
