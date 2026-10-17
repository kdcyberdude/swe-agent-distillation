"""Parse saved actor replies with native vLLM parsers; never execute commands."""
import json
from pathlib import Path

from inference_bench import sha, write


def valid_bash_calls(calls):
    if not calls:
        return False
    for call in calls:
        if call.function.name != "bash":
            return False
        try:
            arguments = json.loads(call.function.arguments)
        except (TypeError, ValueError):
            return False
        if not isinstance(arguments, dict) or not isinstance(arguments.get("command"), str):
            return False
    return True


def analyze(job):
    from transformers import AutoTokenizer
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.reasoning import ReasoningParserManager
    from vllm.tool_parsers import ToolParserManager
    if json.loads((job / "receipt.json").read_text())["exit_code"] != 0:
        raise ValueError("Require complete replay before syntax qualification")
    command = json.loads((job / "job.json").read_text())["command"]
    spec = json.loads(Path(command[command.index("--spec") + 1]).read_text())
    completion = json.loads((job / "worker/completion.json").read_text())
    model = completion["model"]
    data_path = Path(spec["data"][model])
    if sha(data_path) != spec["data_sha256"][model]:
        raise ValueError("Pinned actor histories changed")
    data = json.loads(data_path.read_text())
    rows = []
    for engine in sorted((job / "worker").glob("engine[0-9]*")):
        if not engine.is_dir():
            continue
        provenance = json.loads((engine / "provenance.json").read_text())
        tokenizer = AutoTokenizer.from_pretrained(provenance["config"]["model"], local_files_only=True)
        tool_class = ToolParserManager.get_tool_parser("qwen3_xml" if model == "qwen" else "gemma4")
        reasoning_class = ReasoningParserManager.get_reasoning_parser("qwen3" if model == "qwen" else "gemma4")
        request = ChatCompletionRequest(model="offline-replay-syntax-only",
            messages=[{"role": "user", "content": ""}], tools=data["tools"], tool_choice="auto",
            # Earlier replay data predates explicit template metadata and used medium.
            skip_special_tokens=False, chat_template_kwargs=data.get("chat_template_kwargs", {
                "enable_thinking": model == "qwen",
                **({"reasoning_effort": "medium", "preserve_thinking": True} if model == "qwen" else {})}))
        for path in sorted(engine.glob("*.?.json")):
            item = json.loads(path.read_text())
            for reply in item["replies"]:
                ids = data["sessions"][reply["session_id"]]["turns"][item["turn"]]["prompt_token_ids"]
                raw = tokenizer.decode(reply["token_ids"], skip_special_tokens=False)
                reasoning = reasoning_class(tokenizer)
                reasoning.adjust_initial_state_from_prompt(ids)
                thought, content = reasoning.extract_reasoning(raw, request)
                parser = tool_class(tokenizer, tools=request.tools)
                parsed = parser.extract_tool_calls(content or "", request)
                rows.append(dict(policy=item["policy"], turn=item["turn"], session_id=reply["session_id"],
                    task=data["sessions"][reply["session_id"]]["source"],
                    valid_bash_tool_call=parsed.tools_called and valid_bash_calls(parsed.tool_calls),
                    number_of_calls=len(parsed.tool_calls), reasoning_closed=content is not None,
                    finish_reason=reply["finish_reason"], output_tokens=len(reply["token_ids"])))
    if len(rows) != 54:
        raise ValueError("Require all54 replay calls")
    return dict(job=str(job), receipt_sha256=sha(job / "receipt.json"), rows=rows,
        summary={policy: dict(valid=sum(r["valid_bash_tool_call"] for r in rows if r["policy"] == policy),
            total=18, reasoning_unclosed=sum(not r["reasoning_closed"] for r in rows if r["policy"] == policy),
            output_limited=sum(r["finish_reason"] == "length" for r in rows if r["policy"] == policy))
            for policy in ("cold_before", "warm", "cold_after")},
        scope="Official vLLM reasoning/tool parsing and retained bash schema only. Commands never execute. "
              "Syntax validity does not establish command correctness, task success, or model quality.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write(args.output, analyze(args.job))
