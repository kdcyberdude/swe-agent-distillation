"""Root-launched saved-source compaction plus one nonexecuted continuation.

No Docker, GPU loading, service, or lease actions. The root must bind and bound
the caller and selected warm service. Every HTTP body and tokenizer result is saved.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "benchmarks"), str(Path(__file__).parent)]
import resum_context
import grounded_summary_compaction_v1 as grounded


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def saved_source(run, commit):
    requests = rows(run / "context_requests.jsonl")
    events = [row for row in rows(run / "context_events.jsonl") if row.get("event") == "compaction"]
    event = events[commit]
    prefix = []
    for prior in events[:commit + 1]:
        chunks = sorted((row for row in requests if row.get("kind") == "summary_chunk"
                         and row.get("source_sha256") == prior["source_sha256"]), key=lambda row: row["chunk_index"])
        text = "".join(row["chunk_text"] for row in chunks)
        if hashlib.sha256(text.encode()).hexdigest() != prior["source_sha256"]:
            raise ValueError("Saved complete projected source hash differs")
        source = json.loads(text)
        if [row["source_message_index"] for row in source] != list(range(len(prefix) + 2, prior["source_end"])):
            raise ValueError("Saved projected source has a gap")
        prefix.extend(row["message"] for row in source)
    base = next(row["messages"][:2] for row in requests if row.get("request_kind") == "agent")
    with (run / "actual_http_calls.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["request_kind"] == "agent":
                tools = json.loads(row["request_body_utf8"])["tools"]
                break
    if len(tools) != 1:
        raise ValueError("Expected exact single Bash schema")
    return base + prefix, tools[0], event


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--commit-index", type=int, default=0)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--summary-cap", type=int, default=4096)
    args = parser.parse_args()
    endpoint = urlsplit(args.base_url)
    if endpoint.scheme != "http" or endpoint.hostname != "127.0.0.1" or endpoint.path != "/v1":
        raise ValueError("Root-bound local /v1 service required")
    run = args.run_dir.resolve()
    output = args.output_dir.resolve()
    lab = ROOT / "grpo_workstation_lab/experiments"
    if not run.is_relative_to(lab) or not output.is_relative_to(lab) or output.exists():
        raise ValueError("Read actual lab evidence and create a fresh lab output")
    full, tool, event = saved_source(run, args.commit_index)
    output.mkdir(mode=0o700)
    calls = []
    def query(messages, *, max_tokens, summary):
        body = {"model": args.model, "messages": messages, "max_tokens": max_tokens,
            "temperature": 1, "top_p": 1, "top_k": 0, "min_p": 0,
            "repetition_penalty": 1, "presence_penalty": 0, "frequency_penalty": 0,
            "n": 1, "stream": False, "seed": 42, "logprobs": True, "top_logprobs": 0,
            "return_token_ids": True, "return_tokens_as_token_ids": True, "include_reasoning": True}
        if summary:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        else:
            body["tools"] = [tool]
        encoded = json.dumps(body, ensure_ascii=False).encode()
        request = Request(args.base_url + "/chat/completions", data=encoded,
                          headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=600) as response:
            raw = response.read()
            status = response.status
        value = json.loads(raw)
        row = {"request_kind": "frozen_compactor" if summary else "agent",
            "request_body_utf8": encoded.decode(), "request_body_sha256": hashlib.sha256(encoded).hexdigest(),
            "response_body_utf8": raw.decode(), "response_body_sha256": hashlib.sha256(raw).hexdigest(),
            "http_status": status}
        calls.append(row)
        with (output / "actual_http_calls.jsonl").open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(**choice["message"]),
            finish_reason=choice["finish_reason"]) for choice in value["choices"]],
            usage=SimpleNamespace(**value["usage"])) if summary else value
    manager = resum_context.ContextManager(model=args.model, tokenize_base=args.base_url,
        run_dir=output, mode="summary", context=32768, max_output_tokens=2048,
        threshold=24576, summary_max_tokens=args.summary_cap, temperature=1, top_p=1, seed=42,
        tool_schema=tool, prepare_messages=lambda messages: messages,
        model_query=lambda messages, **kwargs: query(messages, summary=False, **kwargs),
        summary_query=lambda messages, **kwargs: query(messages, summary=True, **kwargs),
        safety_margin=256, task_id="rich_4070", rollout_id=output.name,
        checkpoint_id="base", summary_checkpoint_id="base")
    original_tokenize = manager.tokenize
    def tokenize(messages, *, tools):
        count, ids = original_tokenize(messages, tools=tools)
        if count != len(ids):
            raise ValueError("Actual tokenizer count/ID equality failed")
        manager._log("actual_tokenizer_calls.jsonl", {"messages": messages, "tools": tools,
            "input_tokens": count, "input_token_ids": ids})
        return count, ids
    manager.tokenize = tokenize
    grounded.grounded_incremental(resum_context.ContextManager._summarize_incremental,
        manager, full, full[2:], source_begin=2, source_end=len(full))
    continuation = manager.query(full)
    result = {"status": "actual_saved_source_grounded_compaction_and_nonexecuted_continuation",
        "original_run": str(run), "original_commit": event, "committed_memory": manager.summary,
        "summary_calls": len(calls) - 1, "agent_calls": 1, "context_stats": manager.stats,
        "continuation_response_id": continuation["id"], "no_tool_command_executed": True,
        "semantic_qualification": "root_must_inspect_protected_real_counterexamples_and_native_joins",
        "quality_or_learning_gain_claim": False}
    (output / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in ("status", "summary_calls", "agent_calls", "continuation_response_id")}))


if __name__ == "__main__":
    main()
