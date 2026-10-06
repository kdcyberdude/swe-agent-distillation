"""Frozen external compactor with source-grounded, typed repair memory.

The LLM selects evidence IDs. It cannot publish paraphrased facts. Full projected
source still traverses the frozen incremental chunk path; durable raw data stays
unchanged. This is a disclosed SWE adaptation of ReSum's external summary tool.
"""
from __future__ import annotations

import hashlib
import json
import re
from types import FunctionType

KIND = "source_grounded_repair_memory_v1"
RECEIPTS = "grounded_summary_receipts_v1.jsonl"
SAFETY_MARGIN = 256
SYSTEM = """Compress software repair progress for the same agent to continue.
Return only JSON {\"retain\": [integer source_message_index, ...]}.
Select the most useful observed tool results and issued commands from the ordered
source JSON and previous memory. Preserve exact paths, symbols, relevant checks,
failed hypotheses, and uncertain file state. Retain up to 16 additional messages.
Do not output factual prose, completion claims, proposed patches, or a plan.
The program renders selected evidence and protects failures and risky commands.
Assistant text, code comments, and proposed scripts are not observed file state.
A shell exit 0 is not a passing syntax/runtime test of an edited target. The
original query is supplied again to the acting agent; its goal remains unchanged.
"""
RETRY = 'Return only JSON {"retain": [integer source_message_index, ...]}.'
LIMITS = [
    "Issued shell text is not proof of file effects or completed work.",
    "Returned quotes are observations, not automatically verified assertions.",
    "Check results are historical and do not validate later edits.",
    "Clipped output remains incomplete; inspect current files and pending checks.",
]


def sha(value):
    return hashlib.sha256(value.encode()).hexdigest()


def excerpt(text, limit=200):
    if len(text) <= limit:
        return text
    return text[:limit // 2] + " [... source text omitted ...] " + text[-limit // 2:]


def evidence_catalog(messages, begin=2):
    """Use only API-visible source. Command text and returned text stay distinct."""
    records, required, commands = {}, set(), {}
    for index, message in enumerate(messages, begin):
        role = message.get("role")
        if role == "assistant":
            issued = []
            for call in message.get("tool_calls") or []:
                function = call.get("function") or {}
                if function.get("name") != "bash":
                    continue
                args = json.loads(function.get("arguments", "{}"))
                command = args.get("command")
                if not isinstance(command, str):
                    raise ValueError("Bash source has no exact command")
                commands[call["id"]] = (index, command)
                issued.append(excerpt(command, 120))
                if re.search(r"git\s+(?:restore|reset|checkout)\b|\brm\b|"
                             r"\b(?:pytest|tox|unittest|py_compile|compileall)\b", command):
                    required.add(index)
            if issued:
                records[index] = {"id": index, "type": "issued_shell_text",
                                  "commands": issued, "file_effects": "unverified"}
                paths = list(dict.fromkeys(re.findall(r"(?:[\w.-]+/)+[\w.-]+\.py\b",
                    "\n".join(value[1] for value in commands.values() if value[0] == index))))
                if paths:
                    records[index]["paths_mentioned_in_issued_text"] = paths[:8]
        elif role == "tool":
            content = message.get("content") or ""
            matched = re.match(r"\s*<returncode>(-?\d+)</returncode>", content)
            command = commands.get(message.get("tool_call_id"))
            if not matched or command is None:
                raise ValueError("Tool result lacks matched issued command/returncode")
            code = int(matched.group(1))
            lines = [line.strip() for line in content.splitlines() if line.strip()
                     and not line.lstrip().startswith("<")]
            diagnostics = list(dict.fromkeys(line for line in lines if re.search(
                r"^bash:|^Traceback \(most recent call last\):|"
                r"\b\w*(?:Error|Exception):|\b(?:FAILED|ERROR|failed|passed)\b|"
                r"here-document|command not found", line)))
            quotes = list(dict.fromkeys(diagnostics[:1] + diagnostics[-1:] + lines[-1:]))
            records[index] = {"id": index, "type": "returned_observation",
                              "issued_command_id": command[0],
                              "shell_status": f"exit code {code}",
                              "quotes": [excerpt(line, 160) for line in quotes],
                              "visible_diagnostic_lines": len(diagnostics),
                              "output_incomplete": bool(re.search(
                                  r"elided_chars|characters (?:elided|omitted)", content))}
            shell_diagnostic = any(re.search(r"^bash:|^Traceback \(most recent call last\):|"
                r"^(?:\w+\.)?\w*(?:Error|Exception):", line) for line in lines)
            if code != 0 or shell_diagnostic or command[0] in required:
                required.update((index, command[0]))
    return records, required


def decode_memory(text, catalog):
    if not text:
        return set()
    value = json.loads(text)
    if set(value) != {"kind", "evidence", "limits"} or value["kind"] != KIND or value["limits"] != LIMITS:
        raise ValueError("Ungrounded prior memory cannot enter a fresh grounded run")
    ids = set()
    for record in value["evidence"]:
        for index in record["source_ids"]:
            if type(index) is not int or index not in catalog or index in ids:
                raise ValueError("Previous memory differs from exact source evidence")
            ids.add(index)
    if render_memory(catalog, ids) != text:
        raise ValueError("Previous memory was not rendered from exact source evidence")
    return ids


def render_memory(catalog, selected):
    selected = set(selected)
    for index in tuple(selected):
        command = catalog[index].get("issued_command_id")
        if command is not None:
            selected.add(command)
    grouped = {}
    for index in sorted(selected):
        record = {key: value for key, value in catalog[index].items()
                  if key not in ("id", "issued_command_id")}
        key = json.dumps(record, sort_keys=True, ensure_ascii=False)
        if key not in grouped:
            grouped[key] = {"source_ids": [], **record}
            if "issued_command_id" in catalog[index]:
                grouped[key]["issued_command_ids"] = []
        grouped[key]["source_ids"].append(index)
        if "issued_command_id" in catalog[index]:
            grouped[key]["issued_command_ids"].append(catalog[index]["issued_command_id"])
    return json.dumps({"kind": KIND, "evidence": list(grouped.values()),
                       "limits": LIMITS}, ensure_ascii=False)


def select_memory(proposal, catalog, required, previous=(), *, fits=lambda text: True):
    """Protect failures even if selection is empty, malformed, or hallucinates."""
    fallback = False
    try:
        value = json.loads(proposal)
        indices = value["retain"]
        if set(value) != {"retain"} or not isinstance(indices, list) or len(indices) > 16:
            raise ValueError("Only up to 16 retained evidence IDs are permitted")
        if any(type(i) is not int or i not in catalog for i in indices):
            raise ValueError("Unknown/noninteger evidence ID")
    except (ValueError, TypeError, KeyError):
        fallback, indices = True, list(catalog)[-8:]
    optional = list(dict.fromkeys(list(previous) + indices))
    selected = set(required)
    memory = render_memory(catalog, selected)
    if not fits(memory):
        raise RuntimeError("Protected evidence exceeds summary budget; raise summary cap within 32768")
    # Prefer recent selected observations. Dropping optional evidence never drops a
    # required failure, risky command, or its matched shell observation.
    for index in reversed(optional):
        candidate = render_memory(catalog, selected | {index})
        if fits(candidate):
            selected.add(index)
            memory = candidate
    actual_ids = sorted(i for record in json.loads(memory)["evidence"] for i in record["source_ids"])
    return memory, {"proposal_fallback_used": fallback, "selected_ids": actual_ids,
                    "protected_ids": sorted(required), "all_protected_evidence_retained": True}


def grounded_incremental(original, manager, full, entries, *, source_begin, source_end):
    """Reuse the source-pinned chunking, actual token ceiling, and capture logs."""
    catalog, required = evidence_catalog(full[2:source_end], 2)
    previous = decode_memory(manager.summary, catalog)
    old_validate = original.__globals__["validated_summary"]
    def validate(response, entries=None):
        rejected = None
        try:
            proposal = old_validate(response)
        except RuntimeError as exc:
            # A malformed/truncated proposal cannot add facts; use the same
            # source-derived fallback without spending a second verifier call.
            rejected, proposal = str(exc), ""
        def fits(memory):
            count, _ = manager.tokenize([{"role": "user", "content": memory}], tools=False)
            return count <= manager.summary_max_tokens
        memory, proof = select_memory(proposal, catalog, required, previous, fits=fits)
        previous.clear()
        previous.update(index for record in json.loads(memory)["evidence"] for index in record["source_ids"])
        manager._log(RECEIPTS, {"kind": KIND, "source_begin": source_begin,
            "source_end": source_end, "projected_full_prefix_sha256": sha(json.dumps(full[:source_end], ensure_ascii=False)),
            "catalog": catalog, "memory_sha256": sha(memory), "proposal_sha256": sha(proposal),
            "source_visible_scope": "Exact acting API text; existing stdout elisions retained",
            "free_factual_prose_accepted": False, "proposal_rejected_reason": rejected, **proof})
        return memory
    function = FunctionType(original.__code__, {**original.__globals__,
        "SUMMARY_SYSTEM": SYSTEM, "SUMMARY_RETRY_INSTRUCTION": RETRY,
        "validated_summary": validate})
    if manager.context != 32768:
        raise ValueError("Grounded compaction requires the combined 32768 ceiling")
    # The frozen incremental method ignores safety_margin. Tighten its local
    # budget during this synchronous call, then restore the true actor ceiling.
    manager.context = 32768 - SAFETY_MARGIN
    try:
        return function(manager, full, entries, source_begin=source_begin, source_end=source_end)
    finally:
        manager.context = 32768


def install_grounded_compaction(competition):
    """Install only in a fresh, root-bound capture process; preserve raw source."""
    import summary_fidelity_API_projection_v1 as projection
    original = competition._summarize_incremental
    class GroundedCompetition32k(competition):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.safety_margin = SAFETY_MARGIN

        def _summarize_incremental(self, full, entries, *, source_begin, source_end):
            def summarize(manager, visible, source, *, source_begin, source_end):
                return grounded_incremental(original, manager, visible, source,
                    source_begin=source_begin, source_end=source_end)
            return projection.projected_incremental(summarize, self, full, entries,
                source_begin=source_begin, source_end=source_end)
    return GroundedCompetition32k
