"""Select unpadded actor histories; never load grading or reference-patch files."""
import ast
import json
from pathlib import Path

from inference_bench import ROOT, sha, write
from inference_qwen import CHAT_TEMPLATE_KWARGS

ALLOWED = {"role", "content", "tool_calls", "tool_call_id", "reasoning_content"}
TARGETS = (4096, 8192, 20480, 24576, 25600, 26624)


def actor_messages(messages):
    result = []
    for message in messages:
        if message["role"] not in {"system", "user", "assistant", "tool"}:
            break
        clean = {k: v for k, v in message.items() if k in ALLOWED and v is not None}
        # Both official templates require structured function arguments.
        for call in clean.get("tool_calls", []):
            call = {**call, "function": dict(call["function"])}
            arguments = call["function"].get("arguments", {})
            if isinstance(arguments, str):
                call["function"]["arguments"] = json.loads(arguments)
            clean.setdefault("_calls", []).append(call)
        if "_calls" in clean:
            clean["tool_calls"] = clean.pop("_calls")
        result.append(clean)
    return result


def tool_schema():
    path = ROOT / "benchmarks/vendor/mini-swe-agent/src/minisweagent/models/utils/actions_toolcall.py"
    tree = ast.parse(path.read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "BASH_TOOL"
                                              for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError("Cannot locate the retained harness's bash schema")


def render(tokenizer, messages, qwen):
    kwargs = dict(tools=[tool_schema()], tokenize=True, add_generation_prompt=True,
                  return_dict=False, enable_thinking=qwen)
    if qwen:
        kwargs.update(CHAT_TEMPLATE_KWARGS)
    return tokenizer.apply_chat_template(messages, **kwargs)


def common_prefix(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def select_sessions(histories, targets=TARGETS):
    """Choose three consecutive model calls per session, keeping 1K output headroom."""
    sessions, used = [], set()
    for target in targets:
        options = []
        for source, calls in histories.items():
            if source in used:
                continue
            for index in range(len(calls) - 2):
                turns = calls[index:index + 3]
                lengths = [len(c["prompt_token_ids"]) for c in turns]
                if lengths != sorted(lengths) or lengths[0] == lengths[-1] or max(lengths) > 31744:
                    continue
                options.append((abs(lengths[0] - target), source, index, turns))
        if not options:
            raise ValueError("Insufficient complete real histories within 32K")
        distance, source, index, turns = min(options, key=lambda x: x[:3])
        if distance > max(2048, target * .12):
            raise ValueError(f"No real session sufficiently close to {target}: {distance}")
        used.add(source)
        sessions.append(dict(session_id=len(sessions), target_prompt_tokens=target,
                             source=source, turns=turns))
    return sessions


def prepare(model, qwen, output):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    records = ROOT / "benchmarks/inference_records/episodes"
    histories, sources = {}, {}
    tasks = json.loads((ROOT / "benchmarks/task_ids.json").read_text())
    # One unmodified retained snapshot per instance; inspect only actor messages.
    for path in sorted(records.glob("gemma-4-31b-it-qat-w4a16-ct/mini-swe-agent/*/*/trajectory.json")):
        instance = path.parents[1].name
        if instance in histories:
            continue
        messages = actor_messages(json.loads(path.read_text())["messages"])
        calls = []
        for index, message in enumerate(messages):
            if message["role"] != "assistant" or not index or messages[index - 1]["role"] != "tool":
                continue
            ids = render(tokenizer, messages[:index], qwen)
            if len(ids) > 31744:
                break
            calls.append(dict(message_index=index, prompt_token_ids=ids))
        histories[instance] = calls
        sources[instance] = dict(path=str(path), sha256=sha(path), instance_id=instance,
                                 task_number=tasks.index(instance) + 1)
    sessions = select_sessions(histories)
    for session in sessions:
        session["source"] = sources[session["source"]]
        previous = []
        for turn in session["turns"]:
            turn["shared_prefix_with_previous"] = common_prefix(previous, turn["prompt_token_ids"])
            previous = turn["prompt_token_ids"]
    write(output, dict(model=str(model), qwen=qwen, sessions=sessions,
        chat_template_kwargs=dict(CHAT_TEMPLATE_KWARGS) if qwen else dict(enable_thinking=False),
        tools=[tool_schema()], model_config_sha256=sha(Path(model) / "config.json"),
        tokenizer_sha256=sha(Path(model) / "tokenizer.json"),
        tokenizer_config_sha256=sha(Path(model) / "tokenizer_config.json"),
        scope="Immutable real actor-history replay; generated replies are not fed into later "
              "recorded turns. Measures serving work, not closed-loop task success. "
              "No padding, truncation, verifier inputs, or reference fixes.",
        context_limit=32768, maximum_output_tokens=2048))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--qwen", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.model, args.qwen, args.output)
