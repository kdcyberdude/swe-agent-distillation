"""Bound mini-SWE chat requests while leaving its durable trajectory intact."""

from __future__ import annotations

import copy
import hashlib
import json
import re
import time
from pathlib import Path
from urllib.request import Request, urlopen


SUMMARY_SYSTEM = """Summarize progress on this software repair task for the same agent to continue.
Keep the issue requirements, exact paths and symbols, edits already made, test commands and
outcomes, failed hypotheses, unresolved questions, and the next useful action. Distinguish
observed facts from guesses. The repository workspace and edits persist. Be concise.
Aim for at most 1,500 tokens. Do not include code blocks or proposed file edits.
Report failed commands and their effects. Call an edit verified only after a syntax
check or test passes; otherwise label it attempted and state what remains unchecked.
"""

SUMMARY_RETRY_INSTRUCTION = (
    "Return only a factual progress summary: completed work, test results, unresolved work, "
    "and next action. State every exit 124 timeout and traceback. An earlier HTTP 200 does "
    "not prove a later request succeeded. Without a later passing test, label edits "
    "unverified and do not claim success. No internal thoughts or code blocks."
)


def validated_summary(response, entries: list[dict] | None = None) -> str:
    choice = response.choices[0]
    content = choice.message.content or ""
    if getattr(choice, "finish_reason", None) == "length":
        raise RuntimeError("Summarizer reached its output token limit")
    if not content.strip():
        raise RuntimeError("Summarizer returned an empty summary")
    if content.lstrip().startswith(("<thought>", "<think>")):
        raise RuntimeError("Summarizer returned visible internal thoughts")
    if content.count("```") % 2:
        raise RuntimeError("Summarizer returned an unclosed code fence")
    if entries is not None:
        error = summary_evidence_error(content, entries)
        if error:
            raise RuntimeError(error)
    return content.strip()


def summary_evidence_error(summary: str, entries: list[dict]) -> str | None:
    """Check timeout evidence that a progress summary must retain."""
    commands: dict[str, str] = {}
    results: list[tuple[int, str]] = []
    for entry in entries:
        if entry.get("role") == "assistant":
            for call in entry.get("tool_calls") or []:
                function = call.get("function") or {}
                if function.get("name") != "bash":
                    continue
                try:
                    arguments = json.loads(function["arguments"])
                    command = arguments.get("command") if isinstance(arguments, dict) else None
                    if isinstance(command, str) and command:
                        commands[call["id"]] = command
                except (KeyError, TypeError, json.JSONDecodeError):
                    continue
        elif entry.get("role") == "tool":
            content = entry.get("content") or ""
            match = re.match(r"\s*<returncode>(-?\d+)</returncode>", content)
            command = commands.get(entry.get("tool_call_id"))
            if match and command:
                results.append((int(match.group(1)), command))
    timeouts = [index for index, (code, _) in enumerate(results) if code == 124]
    if not timeouts:
        return None
    if not re.search(r"\b(?:timed?\s*out|timeouts?|exit(?:\s+code|\s+status)?\s*124|returncode\s*124|rc\s*124)\b",
                     summary, re.IGNORECASE):
        return "Summary omitted an observed bash timeout (exit code 124)"
    def is_test_command(command: str) -> bool:
        line = next((line.strip() for line in reversed(command.splitlines()) if line.strip()), "")
        return bool(re.match(
            r"(?:\S*/)?(?:pytest|tox)\b|(?:\S*/)?python(?:\d+(?:\.\d+)?)?\s+"
            r"(?:-m\s+(?:pytest|unittest)\b|\S*(?:test|verify)\S*\.py\b)", line))
    later_test_passed = any(code == 0 and is_test_command(command)
                            for code, command in results[timeouts[-1] + 1:])
    if not later_test_passed and re.search(
            r"\b(?:verified|verification succeeded|tests? passed|tests? succeeded|runtime test confirmed)\b",
            summary, re.IGNORECASE):
        return "Summary claimed verification without a later successful test after exit code 124"
    return None


def interaction_blocks(messages: list[dict], start: int = 2) -> list[tuple[int, int, list[dict]]]:
    """Group an assistant action with all of its following tool observations."""
    blocks: list[tuple[int, int, list[dict]]] = []
    for index in range(start, len(messages)):
        message = messages[index]
        if message.get("role") == "assistant" or not blocks:
            blocks.append((index, index + 1, [message]))
        else:
            begin, _, entries = blocks[-1]
            blocks[-1] = (begin, index + 1, entries + [message])
    return blocks


def bounded_message(message: dict, observation_chars: int = 12000) -> dict:
    """Trim only working copies; the source trajectory retains complete output."""
    item = copy.deepcopy(message)
    if item.get("role") in ("tool", "user") and isinstance(item.get("content"), str):
        content = item["content"]
        if len(content) > observation_chars:
            head = observation_chars // 2
            item["content"] = (content[:head] +
                               f"\n[... {len(content) - observation_chars} characters omitted from this prompt ...]\n" +
                               content[-(observation_chars - head):])
    return item


def command_result_anchors(entries: list[dict], limit: int = 3) -> str:
    """Keep compact, matched evidence of nonzero results and zero-exit Bash diagnostics."""
    commands: dict[str, str] = {}
    findings = []
    for entry in entries:
        if entry.get("role") == "assistant":
            for call in entry.get("tool_calls") or []:
                function = call.get("function") or {}
                if function.get("name") != "bash":
                    continue
                try:
                    arguments = json.loads(function["arguments"])
                    command = arguments.get("command") if isinstance(arguments, dict) else None
                    if isinstance(command, str) and command:
                        commands[call["id"]] = command
                except (KeyError, TypeError, json.JSONDecodeError):
                    continue
        elif entry.get("role") == "tool":
            content = entry.get("content") or ""
            match = re.match(r"\s*<returncode>(-?\d+)</returncode>", content)
            command = commands.get(entry.get("tool_call_id"))
            if not match or not command:
                continue
            code = int(match.group(1))
            output_match = re.search(r"<output>(.*?)</output>", content, re.DOTALL)
            if (code == 1 and re.match(r"^\s*(?:grep|rg)\b", command)
                    and output_match and not output_match.group(1).strip()):
                continue  # A search with no matches is expected.
            output = output_match.group(1) if output_match else content
            lines = [line.strip() for line in output.splitlines() if line.strip()]
            if code == 0:
                lines = [line for line in lines if re.match(
                    r"^bash: .*?(?:command not found|warning: here-document)", line)]
                if not lines:
                    continue
            findings.append((command.splitlines()[0][:160],
                             hashlib.sha256(command.encode()).hexdigest(),
                             code, " | ".join(lines[-2:])[-350:]))
    if not findings:
        return ""
    recent = findings[-limit:]
    rows = ["Observed nonzero command results:" if all(code != 0 for _, _, code, _ in recent)
            else "Observed command results requiring review:"]
    for head, digest, code, detail in recent:
        label = "error tail" if code else "diagnostic tail"
        rows.append(f"- bash command: {head} [command SHA256 {digest}]; "
                    f"exit code {code}; {label}: {detail}")
    rows.append("For any affected edit, state whether a later syntax check or test verified "
                "it; otherwise mark the edit unverified.")
    if any(code == 0 for _, _, code, _ in recent):
        rows.append("A zero-exit shell diagnostic alone does not prove the entire edit failed.")
    return "\n\n" + "\n".join(rows)


class ContextManager:
    def __init__(self, *, model: str, tokenize_base: str, run_dir: Path, mode: str,
                 policy_base: str | None = None, summary_model: str | None = None,
                 policy_version: str = "base", summary_checkpoint_id: str = "",
                 task_id: str = "", rollout_id: str = "", checkpoint_id: str = "",
                 policy_precision: str = "unknown",
                 context: int, max_output_tokens: int, threshold: int,
                 summary_max_tokens: int, temperature: float | None, top_p: float | None,
                 seed: int | None, tool_schema: dict | None,
                 prepare_messages, model_query, summary_query, safety_margin: int = 256,
                 lab_exact_ceiling: bool = False):
        if not lab_exact_ceiling or context != 32768:
            raise ValueError("GRPO 32K fork requires exact-token mode and a 32,768-token combined context")
        if max_output_tokens < 1 or summary_max_tokens < 1:
            raise ValueError("Positive requested output budgets required")
        self.model = model
        self.policy_base = policy_base or model
        self.summary_model = summary_model or model
        self.policy_version = policy_version
        self.summary_checkpoint_id = summary_checkpoint_id or checkpoint_id
        tokenize_root = tokenize_base.rstrip("/")
        if tokenize_root.endswith("/v1"):
            tokenize_root = tokenize_root[:-3]
        self.tokenize_url = tokenize_root + "/tokenize"
        self.run_dir = run_dir
        self.mode = mode
        self.context = context
        self.max_output_tokens = max_output_tokens
        self.threshold = threshold
        self.summary_max_tokens = summary_max_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.seed = seed
        self.tool_schema = tool_schema
        self.prepare_messages = prepare_messages
        self.model_query = model_query
        self.summary_query = summary_query
        self.lab_exact_ceiling = lab_exact_ceiling
        self.safety_margin = 0 if lab_exact_ceiling else safety_margin
        self.summary = ""
        self.summary_cursor = 2
        self.agent_call_index = 0
        self.current_request_index: int | None = None
        self.last_token_ids: list[int] = []
        self.task_id = task_id
        self.rollout_id = rollout_id
        self.checkpoint_id = checkpoint_id
        self.policy_precision = policy_precision
        self.stats = {"summary_count": 0, "summary_seconds": 0.0,
                      "summary_input_tokens": 0, "summary_output_tokens": 0,
                      "max_observed_context_tokens": 0, "context_errors": []}

    def _log(self, name: str, data: dict) -> None:
        with (self.run_dir / name).open("a") as output:
            output.write(json.dumps(data, ensure_ascii=False, default=str) + "\n")

    def tokenize(self, messages: list[dict], *, tools: bool) -> tuple[int, list[int]]:
        payload = {"model": self.model if tools else self.summary_model,
                   "messages": messages}
        if tools and self.tool_schema is not None:
            payload["tools"] = [self.tool_schema]
        if not tools:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        request = Request(self.tokenize_url, data=json.dumps(payload).encode(),
                          headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=120) as response:
            result = json.load(response)
        if (not isinstance(result.get("tokens"), list)
                or type(result.get("count")) is not int
                or result["count"] != len(result["tokens"])
                or any(type(token) is not int or token < 0 for token in result["tokens"])):
            raise RuntimeError("Tokenizer count and exact token IDs differ in lab mode")
        return int(result["count"]), result["tokens"]

    def _bounded_message(self, message: dict, observation_chars: int = 12000) -> dict:
        result = bounded_message(message, observation_chars)
        if result != message:
            def digest(value):
                return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
            self._log("context_events.jsonl", {
                "event": "working_prompt_truncation", "segment_index": self.agent_call_index,
                "role": message.get("role"), "tool_call_id": message.get("tool_call_id"),
                "source_sha256": digest(message), "working_sha256": digest(result),
                "source_content_chars": len(message["content"]),
                "working_content_chars": len(result["content"]),
                "observation_chars": observation_chars, "durable_source_unchanged": True})
        return result

    def _base(self, full: list[dict]) -> list[dict]:
        return copy.deepcopy(full[:2])

    def _working(self, full: list[dict], blocks: list[tuple[int, int, list[dict]]]) -> list[dict]:
        messages = self._base(full)
        if self.summary:
            messages.append({"role": "user", "content": "Progress summary from prior interactions:\n" + self.summary})
        for _, _, entries in blocks:
            messages.extend(copy.deepcopy(entry) if self.lab_exact_ceiling else self._bounded_message(entry)
                            for entry in entries)
        return self.prepare_messages(messages)

    def _count(self, messages: list[dict], *, tools: bool = True) -> int:
        return self.tokenize(messages, tools=tools)[0]

    def _summary_prompt(self, full: list[dict], entries: list[dict]) -> list[dict]:
        # Full tool output remains in trajectory.json. Only tool observations are bounded.
        compact = [self._bounded_message(entry, 6000) for entry in entries]
        payload = [{key: entry[key] for key in ("role", "content", "reasoning_content", "tool_calls", "tool_call_id")
                    if key in entry} for entry in compact]
        return [
            {"role": "system", "content": SUMMARY_SYSTEM},
            {"role": "user", "content": "Original task:\n" + str(full[1].get("content", "")) +
             "\n\nPrevious summary:\n" + self.summary +
             "\n\nNew interactions:\n" + json.dumps(payload, ensure_ascii=False) +
             command_result_anchors(entries)},
        ]

    def _summarize(self, full: list[dict], entries: list[dict], *, source_end: int) -> None:
        prompt = self._summary_prompt(full, entries)
        summary_tokens = min(self.summary_max_tokens, 32768) if self.lab_exact_ceiling else self.summary_max_tokens
        limit = self.context - summary_tokens - self.safety_margin
        if self.lab_exact_ceiling:
            limit = min(limit, 32768)
        started = time.monotonic()
        input_tokens = output_tokens = 0
        try:
            for attempt in range(2):
                request = (prompt if attempt == 0 else
                           prompt + [{"role": "user", "content": SUMMARY_RETRY_INSTRUCTION}])
                count, ids = self.tokenize(request, tools=False)
                if count > limit:
                    raise RuntimeError(f"Summary prompt ({count} tokens) exceeds {limit} token budget")
                self.stats["max_observed_context_tokens"] = max(self.stats["max_observed_context_tokens"], count)
                request_record = {"kind": "summary", "task_id": self.task_id,
                                  "rollout_id": self.rollout_id,
                                  "segment_index": self.agent_call_index,
                                  "policy_version": "frozen_base", "policy_base": self.policy_base,
                                  "policy_precision": self.policy_precision,
                                  "served_model": self.summary_model,
                                  "checkpoint_id": self.summary_checkpoint_id,
                                  "source_end": source_end, "attempt": attempt + 1,
                                  "messages": request, "input_tokens": count, "input_token_ids": ids,
                                  "context_ceiling": self.context,
                                  "requested_output_tokens": self.summary_max_tokens,
                                  "max_tokens": summary_tokens, "combined_reserved_tokens": count + summary_tokens}
                response_tokens = 0
                response_content = None
                finish_reason = None
                try:
                    response = self.summary_query(request, max_tokens=summary_tokens)
                    input_tokens += count
                    usage = getattr(response, "usage", None)
                    response_tokens = (getattr(usage, "completion_tokens", None) or 0) if usage else 0
                    output_tokens += response_tokens
                    response_content = response.choices[0].message.content
                    finish_reason = getattr(response.choices[0], "finish_reason", None)
                    new_summary = validated_summary(response, entries)
                except Exception as exc:
                    self._log("context_requests.jsonl", dict(request_record,
                                                              request_kind="summary_rejected"))
                    self._log("context_events.jsonl", {"event": "summary_rejected",
                              "source_end": source_end, "attempt": attempt + 1,
                              "input_tokens": count, "output_tokens": response_tokens,
                              "finish_reason": finish_reason,
                              "content": response_content,
                              "error": str(exc)})
                    if attempt:
                        raise
                    time.sleep(1)
                else:
                    self._log("context_requests.jsonl", dict(request_record,
                                                              request_kind="summary"))
                    break
        finally:
            duration = time.monotonic() - started
            self.stats["summary_seconds"] += duration
            self.stats["summary_input_tokens"] += input_tokens
            self.stats["summary_output_tokens"] += output_tokens
        self.summary = new_summary
        self.summary_cursor = source_end
        self.stats["summary_count"] += 1
        self._log("context_events.jsonl", {"event": "compaction", "source_end": source_end,
                  "input_tokens": input_tokens, "output_tokens": output_tokens,
                  "attempts": attempt + 1, "finish_reason": finish_reason,
                  "summary": self.summary, "seconds": duration})

    def _summarize_incremental(self, full: list[dict], entries: list[dict], *,
                               source_begin: int, source_end: int) -> None:
        """Feed every source character in ordered bounded chunks; commit only at the end."""
        payload = json.dumps([
            {"source_message_index": source_begin + offset, "message": entry}
            for offset, entry in enumerate(entries)], ensure_ascii=False)
        source_sha256 = hashlib.sha256(payload.encode()).hexdigest()
        summary_tokens = min(self.summary_max_tokens, 32768)
        current = self.summary
        offset = chunk_index = input_tokens = output_tokens = 0
        started = time.monotonic()
        try:
            while offset < len(payload):
                if chunk_index >= 128:
                    raise RuntimeError("Incremental summary exceeded 128 chunks")
                def prompt_for(end: int) -> list[dict]:
                    return [{"role": "system", "content": SUMMARY_SYSTEM},
                            {"role": "user", "content":
                             "Original task:\n" + str(full[1].get("content", "")) +
                             "\n\nPrevious summary:\n" + current +
                             f"\n\nOrdered source JSON chunk {chunk_index}, characters {offset}:{end} " +
                             f"of {len(payload)}, SHA256 {source_sha256}. Preserve failed commands, edits, " +
                             "test results, IDs, and unresolved work. Continue the same summary.\n" +
                             payload[offset:end]}]
                low, high, chosen = offset + 1, len(payload), offset
                while low <= high:
                    middle = (low + high) // 2
                    retry_prompt = prompt_for(middle) + [
                        {"role": "user", "content": SUMMARY_RETRY_INSTRUCTION}]
                    count = self._count(retry_prompt, tools=False)
                    if count <= 32768 and count + summary_tokens <= self.context:
                        chosen, low = middle, middle + 1
                    else:
                        high = middle - 1
                if chosen == offset:
                    raise RuntimeError("Incremental summary header leaves no room for source chunk")
                chunk = payload[offset:chosen]
                chunk_sha256 = hashlib.sha256(chunk.encode()).hexdigest()
                chunk_id = f"{self.rollout_id}/source_{source_begin}_{source_end}/chunk_{chunk_index}"
                for attempt in range(2):
                    messages = prompt_for(chosen)
                    if attempt:
                        messages.append({"role": "user", "content": SUMMARY_RETRY_INSTRUCTION})
                    count, ids = self.tokenize(messages, tools=False)
                    if count > 32768 or count + summary_tokens > self.context:
                        raise RuntimeError("Incremental summary retry exceeds token ceiling")
                    self.stats["max_observed_context_tokens"] = max(
                        self.stats["max_observed_context_tokens"], count)
                    record = {"kind": "summary_chunk", "request_kind": "summary_chunk",
                              "task_id": self.task_id, "rollout_id": self.rollout_id,
                              "segment_index": self.agent_call_index,
                              "policy_version": "frozen_base", "policy_base": self.policy_base,
                              "policy_precision": self.policy_precision,
                              "served_model": self.summary_model,
                              "checkpoint_id": self.summary_checkpoint_id,
                              "source_begin": source_begin, "source_end": source_end,
                              "source_sha256": source_sha256, "source_chars": len(payload),
                              "chunk_id": chunk_id, "chunk_index": chunk_index,
                              "chunk_start": offset, "chunk_end": chosen,
                              "chunk_sha256": chunk_sha256, "chunk_text": chunk,
                              "attempt": attempt + 1, "messages": messages,
                              "input_tokens": count, "input_token_ids": ids,
                              "context_ceiling": self.context,
                              "requested_output_tokens": self.summary_max_tokens,
                              "max_tokens": summary_tokens, "combined_reserved_tokens": count + summary_tokens}
                    response_tokens = 0
                    request_started = time.monotonic()
                    try:
                        input_tokens += count
                        response = self.summary_query(messages, max_tokens=summary_tokens)
                        usage = getattr(response, "usage", None)
                        response_tokens = (getattr(usage, "completion_tokens", None) or 0) if usage else 0
                        output_tokens += response_tokens
                        next_summary = validated_summary(response)
                    except Exception as exc:
                        self._log("context_requests.jsonl", dict(record,
                                  request_kind="summary_chunk_rejected"))
                        self._log("context_events.jsonl", {"event": "summary_chunk_rejected",
                                  "chunk_id": chunk_id, "attempt": attempt + 1,
                                  "input_tokens": count, "output_tokens": response_tokens,
                                  "seconds": time.monotonic() - request_started,
                                  "error": str(exc)})
                        if attempt:
                            raise
                        time.sleep(1)
                    else:
                        self._log("context_requests.jsonl", record)
                        self._log("context_events.jsonl", {"event": "summary_chunk_accepted",
                                  "chunk_id": chunk_id, "chunk_index": chunk_index,
                                  "chunk_start": offset, "chunk_end": chosen,
                                  "chunk_sha256": chunk_sha256, "source_sha256": source_sha256,
                                  "attempts": attempt + 1, "input_tokens": count,
                                  "output_tokens": response_tokens,
                                  "seconds": time.monotonic() - request_started,
                                  "summary": next_summary})
                        current = next_summary
                        break
                offset = chosen
                chunk_index += 1
            error = summary_evidence_error(current, entries)
            if error:
                raise RuntimeError(error)
        finally:
            duration = time.monotonic() - started
            self.stats["summary_seconds"] += duration
            self.stats["summary_input_tokens"] += input_tokens
            self.stats["summary_output_tokens"] += output_tokens
        self.summary = current
        self.summary_cursor = source_end
        self.stats["summary_count"] += 1
        self._log("context_events.jsonl", {"event": "compaction", "mode": "incremental",
                  "source_begin": source_begin, "source_end": source_end,
                  "source_sha256": source_sha256, "source_chars": len(payload),
                  "chunks": chunk_index, "input_tokens": input_tokens,
                  "output_tokens": output_tokens, "summary": current, "seconds": duration})

    def query(self, full: list[dict]) -> dict:
        if len(full) < 2:
            raise ValueError("Expected original system and task messages")
        blocks = interaction_blocks(full, self.summary_cursor if self.mode == "summary" else 2)
        if self.mode == "append":
            working = self.prepare_messages(self._base(full) +
                                            [self._bounded_message(entry) for entry in full[2:]])
        elif self.mode == "recent":
            working = self._working(full, blocks)
            while len(blocks) > 1 and self._count(working) > self.threshold:
                removed = blocks.pop(0)
                self._log("context_events.jsonl", {"event": "recent_block_removed",
                          "source_begin": removed[0], "source_end": removed[1],
                          "source_sha256": hashlib.sha256(json.dumps(removed[2], sort_keys=True).encode()).hexdigest()})
                working = self._working(full, blocks)
        else:
            working = self._working(full, blocks)
            if self._count(working) > self.threshold and (len(blocks) > 1 or
                                                           (self.lab_exact_ceiling and blocks)):
                if self.lab_exact_ceiling:
                    begin, end = blocks[0][0], blocks[-1][1]
                    entries = [entry for _, _, group in blocks for entry in group]
                    try:
                        self._summarize_incremental(full, entries,
                                                    source_begin=begin, source_end=end)
                    except Exception as exc:
                        self.stats["context_errors"].append(str(exc))
                        self._log("context_events.jsonl", {"event": "summary_error",
                                  "source_begin": begin, "source_end": end,
                                  "error": str(exc)})
                        raise
                    blocks = []
                    working = self._working(full, blocks)
                else:
                # Summarize all but the most recent interaction. Chunk at block
                # boundaries so each summarizer request fits the same window.
                    older = blocks[:-1]
                    while older:
                        batch_size = len(older)
                        limit = self.context - self.summary_max_tokens - self.safety_margin
                        while batch_size:
                            entries = [entry for _, _, group in older[:batch_size] for entry in group]
                            prompt = self._summary_prompt(full, entries)
                            if self._count(prompt, tools=False) <= limit:
                                break
                            batch_size -= 1
                        if not batch_size:
                            error = "A complete interaction cannot fit in a summary request"
                            self.stats["context_errors"].append(error)
                            self._log("context_events.jsonl", {"event": "summary_error",
                                      "source_begin": older[0][0], "source_end": older[0][1],
                                      "error": error})
                            raise RuntimeError(error)
                        begin, end = older[0][0], older[batch_size - 1][1]
                        try:
                            self._summarize(full, entries, source_end=end)
                        except Exception as exc:
                            self.stats["context_errors"].append(str(exc))
                            self._log("context_events.jsonl", {"event": "summary_error",
                                      "source_begin": begin, "source_end": end, "error": str(exc)})
                            raise
                        older = older[batch_size:]
                    blocks = blocks[-1:]
                    working = self._working(full, blocks)
        count, token_ids = self.tokenize(working, tools=True)
        # If even the last complete interaction is too large, trim its observation
        # more aggressively. Never split a tool call from its result.
        input_limit = self.context - 1
        if self.mode != "append" and count > input_limit:
            for chars in (4000, 1000, 250):
                working = self._base(full)
                if self.summary:
                    working.append({"role": "user", "content": "Progress summary from prior interactions:\n" + self.summary})
                for _, _, entries in blocks:
                    working.extend(self._bounded_message(entry, chars) for entry in entries)
                working = self.prepare_messages(working)
                count, token_ids = self.tokenize(working, tools=True)
                if count <= input_limit:
                    break
        available = self.context - count - self.safety_margin
        if available < 1:
            error = f"Tokenized prompt ({count}) requires explicit compaction before dispatch in {self.context} context"
            self.stats["context_errors"].append(error)
            self._log("context_events.jsonl", {"event": "compaction_required", "input_tokens": count, "context_ceiling": self.context, "error": error})
            raise RuntimeError(error)
        max_tokens = min(self.max_output_tokens, available, 32768) if self.lab_exact_ceiling else min(self.max_output_tokens, available)
        self.stats["max_observed_context_tokens"] = max(self.stats["max_observed_context_tokens"], count)
        self.last_token_ids = token_ids
        request_index = self.agent_call_index
        self.agent_call_index += 1
        self.current_request_index = request_index
        try:
            self._log("context_requests.jsonl", {"kind": "agent", "request_kind": "agent",
                      "task_id": self.task_id, "rollout_id": self.rollout_id,
                      "segment_index": request_index, "policy_version": self.policy_version,
                      "policy_base": self.policy_base, "policy_precision": self.policy_precision,
                      "served_model": self.model, "checkpoint_id": self.checkpoint_id,
                      "messages": working,
                      "input_tokens": count, "input_token_ids": token_ids,
                      "max_tokens": max_tokens, "requested_output_tokens": self.max_output_tokens,
                      "context_ceiling": self.context, "combined_reserved_tokens": count + max_tokens,
                      "temperature": self.temperature,
                      "top_p": self.top_p, "seed": self.seed,
                      "history_mode": self.mode, "full_message_count": len(full)})
            return self.model_query(working, max_tokens=max_tokens)
        finally:
            self.current_request_index = None
