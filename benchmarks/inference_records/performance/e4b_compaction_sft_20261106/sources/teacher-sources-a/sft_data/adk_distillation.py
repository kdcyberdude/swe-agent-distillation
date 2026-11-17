"""Convert admitted mini/bash episodes to ADK function-call supervision.

Observations remain historical teacher observations, never locally replayed ADK
responses. Admission must run before conversion and again on the converted row.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import re


VERSION = "mini-bash-to-adk-v2"
SENTINEL = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
PATH = re.compile(r"(?<![\w./-])/testbed(?=/|$|[^\w./-])")
FINISH = re.compile(
    rf"echo[ \t]+(?P<quote>['\"]?){SENTINEL}(?P=quote)"
    r"(?:[ \t]*&&[ \t]*cat[ \t]+(?P<path_quote>['\"]?)"
    r"(?:/testbed/)?patch\.txt(?P=path_quote))?"
)
PRIVILEGED = ("reference", "verifier", "privileged", "oracle", "groundtruth",
              "goldpatch", "solutionpatch", "expectedpatch", "finalpatch", "testpatch")


def native_task_text(text):
    """Remove the source harness instructions, keeping the delimited issue."""
    begin, end = '--- BEGIN ISSUE ---', '--- END ISSUE ---'
    if begin in text or end in text:
        if text.count(begin) != 1 or text.count(end) != 1:
            raise ValueError('ambiguous issue envelope')
        text = text.split(begin, 1)[1].split(end, 1)[0].strip()
        if not text:
            raise ValueError('empty issue envelope')
    return PATH.sub('/workspace', text)


def _check_metadata(value):
    if isinstance(value, dict):
        for key, child in value.items():
            compact = re.sub(r"[^a-z0-9]", "", str(key).casefold())
            if any(marker in compact for marker in PRIVILEGED):
                raise ValueError("privileged metadata in messages")
            _check_metadata(child)
    elif isinstance(value, list):
        for child in value:
            _check_metadata(child)


def _observation(message, call_id):
    if message["role"] != "tool" or message.get("tool_calls"):
        raise ValueError("expected one tool observation")
    if message.get("tool_call_id", call_id) != call_id:
        raise ValueError("mismatched tool_call_id")
    if message.get("tool_call_ids", [call_id]) != [call_id]:
        raise ValueError("mismatched tool_call_ids")
    if message.get("name", "bash") != "bash":
        raise ValueError("unsupported observation tool")


def _terminal_tail(tail, call_id):
    if tail and tail[0]["role"] == "tool":
        _observation(tail[0], call_id)
        output = tail[0]["content"]
        try:
            payload = json.loads(output)
        except json.JSONDecodeError:
            payload = None
        if isinstance(payload, dict):
            if payload.get("returncode", 0) != 0 or not isinstance(payload.get("output"), str):
                raise ValueError("ambiguous terminal observation")
            output = payload["output"]
        if not re.search(rf"(?:^|[\n>])[ \t]*{SENTINEL}[ \t]*(?=$|[\r\n<])", output):
            raise ValueError("terminal observation missing submission marker")
        tail = tail[1:]
    if tail and tail[0]["role"] == "assistant" and not tail[0].get("tool_calls"):
        tail = tail[1:]
    if tail:
        raise ValueError("actions after submission")


def convert_episode(episode: dict, system_prompt: str) -> dict:
    """Return a pure conversion of one supported publisher-resolved episode.

    Only normalized mini/bash protocols are supported. Unsupported or ambiguous
    source records raise ``ValueError``.
    """
    if not isinstance(episode, dict) or not isinstance(system_prompt, str) or not system_prompt.strip():
        raise ValueError("episode and nonempty system prompt required")
    source, axes, messages = (episode.get(key) for key in ("source", "axes", "messages"))
    if not isinstance(source, dict) or source.get("dataset_id") not in {
            "nvidia/Open-SWE-Traces", "ricdomolm/mini-coder-trajs-400k"}:
        raise ValueError("unsupported source")
    if source.get("resolved") is not True:
        raise ValueError("source must be publisher-resolved")
    task_text = source.get("task_text")
    if not isinstance(task_text, str) or not task_text.strip() or not isinstance(axes, dict):
        raise ValueError("task text and axes required")
    if not isinstance(messages, list) or len(messages) < 3:
        raise ValueError("missing normalized trajectory")
    _check_metadata(messages)
    reserved_ids = set()
    for message in messages:
        if (not isinstance(message, dict) or not isinstance(message.get("role"), str)
                or message["role"] not in {"system", "user", "assistant", "tool"}
                or not isinstance(message.get("content"), str)
                or any(key in message for key in ("function_call", "action", "actions"))):
            raise ValueError("unsupported normalized message")
        calls = message.get("tool_calls")
        if isinstance(calls, list):
            reserved_ids.update(call["id"] for call in calls
                                if isinstance(call, dict) and isinstance(call.get("id"), str))
        try:
            _check_metadata(json.loads(message["content"]))
        except json.JSONDecodeError:
            pass
    if ([message["role"] for message in messages[:2]] != ["system", "user"]
            or any(message.get("tool_calls") for message in messages[:2])):
        raise ValueError("expected initial system and user messages")
    try:
        original_hash = hashlib.sha256(json.dumps(messages, sort_keys=True, ensure_ascii=False,
            separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    except (TypeError, ValueError) as error:
        raise ValueError("messages must be JSON serializable") from error
    converted = [{"role": "system", "content": system_prompt},
                 {"role": "user", "content": native_task_text(task_text) + "\n\nRepository workspace: /workspace."}]
    used_ids = set()
    position = 2
    while position < len(messages):
        message = messages[position]
        calls = message.get("tool_calls")
        if message["role"] != "assistant" or not isinstance(calls, list) or len(calls) != 1:
            raise ValueError("expected one assistant bash call")
        call = calls[0]
        if not isinstance(call, dict) or call.get("type") != "function":
            raise ValueError("unsupported tool call")
        function = call.get("function")
        if not isinstance(function, dict) or function.get("name") != "bash":
            raise ValueError("only bash source actions are supported")
        arguments = function.get("arguments")
        if not isinstance(arguments, dict) or set(arguments) != {"command"} or not isinstance(arguments["command"], str):
            raise ValueError("expected normalized command arguments")
        command = arguments["command"]
        call_id = call.get("id")
        if call_id is None:
            call_id = f"adk_distillation_call_{position // 2}"
            while call_id in reserved_ids or call_id in used_ids:
                call_id += "_"
        if not isinstance(call_id, str) or not call_id or call_id in used_ids:
            raise ValueError("invalid or duplicate call id")
        used_ids.add(call_id)
        finished = FINISH.fullmatch(command.strip()) is not None
        if SENTINEL in command and not finished:
            raise ValueError("unsupported submission command")
        converted.append({"role": "assistant", "content": PATH.sub("/workspace", message["content"]),
                          "tool_calls": [{"id": call_id, "type": "function", "function": {
                              "name": "submit_patch" if finished else "run_command",
                              "arguments": {} if finished else {
                                  "command": "cd /workspace && " + PATH.sub("/workspace", command)}}}]})
        if finished:
            _terminal_tail(messages[position + 1:], call_id)
            result_source = deepcopy(source)
            result_source.update(protocol_conversion_version=VERSION, original_messages_sha256=original_hash,
                                 original_source_resolved=source["resolved"],
                                 verification="publisher_resolved_not_locally_replayed")
            return {"source": result_source, "axes": deepcopy(axes), "messages": converted}
        if position + 1 >= len(messages):
            raise ValueError("missing tool observation or submission")
        observation = messages[position + 1]
        _observation(observation, call_id)
        converted.append({"role": "tool", "content": PATH.sub("/workspace", observation["content"]),
                          "tool_call_id": call_id, "name": "run_command"})
        position += 2
    raise ValueError("missing terminal submission")
