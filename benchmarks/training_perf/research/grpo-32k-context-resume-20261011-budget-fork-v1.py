"""Pinned, default-off private source fork; no server, framework or learner launch."""
import argparse
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / 'benchmarks/resum_context.py'
SOURCE_SHA = '397465121605210b0683fc3fcc111ce2d797be681383d5d61cef7d66e87b0c4a'
CONTRACT = ROOT / 'benchmarks/training_perf/context_contract.json'
CONTRACT_SHA = '191c6688611829078456bde693c310187fb82ead60f145e14915392be06ff452'


def source_fork():
    raw = SOURCE.read_bytes()
    assert len(raw) < 1024 * 1024 and hashlib.sha256(raw).hexdigest() == SOURCE_SHA
    contract_raw = CONTRACT.read_bytes()
    assert len(contract_raw) < 65536
    assert hashlib.sha256(contract_raw).hexdigest() == CONTRACT_SHA
    contract = json.loads(contract_raw)
    assert contract['context_tokens'] == contract['learner_segment_token_ceiling'] == 32768
    assert contract['scope'] == 'prompt_plus_reasoning_plus_generation'
    assert set(contract['count_includes']) == {'chat_template', 'tool_schemas', 'special_tokens'}
    code = raw.decode()
    edits = []

    def replace(before, after, count=1):
        nonlocal code
        assert code.count(before) == count, before
        code = code.replace(before, after)
        edits.append({'before': before, 'after': after, 'occurrences': count})

    replace('if lab_exact_ceiling and context != 65536:',
            'if not lab_exact_ceiling or context != 32768:')
    replace('Lab exact-token mode requires a 65,536-token context',
            'GRPO 32K fork requires exact-token mode and a 32,768-token combined context')
    replace('        self.model = model\n',
            '        if max_output_tokens < 1 or summary_max_tokens < 1:\n'
            '            raise ValueError("Positive requested output budgets required")\n'
            '        self.model = model\n')
    replace('        if self.lab_exact_ceiling and (not isinstance(result.get("tokens"), list)\n'
            '                                       or result.get("count") != len(result["tokens"])):',
            '        if (not isinstance(result.get("tokens"), list)\n'
            '                or type(result.get("count")) is not int\n'
            '                or result["count"] != len(result["tokens"])\n'
            '                or any(type(token) is not int or token < 0 for token in result["tokens"])):')
    # Keep the actual existing bounded_message implementation, but audit every use.
    start = code.index('class ContextManager:')
    before = code[start:]
    after = before.replace('bounded_message(', 'self._bounded_message(')
    replace(before, after)
    replace('    def _base(self, full: list[dict]) -> list[dict]:', '''    def _bounded_message(self, message: dict, observation_chars: int = 12000) -> dict:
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

    def _base(self, full: list[dict]) -> list[dict]:''')
    replace('                blocks.pop(0)\n', '''                removed = blocks.pop(0)
                self._log("context_events.jsonl", {"event": "recent_block_removed",
                          "source_begin": removed[0], "source_end": removed[1],
                          "source_sha256": hashlib.sha256(json.dumps(removed[2], sort_keys=True).encode()).hexdigest()})
''')
    replace('                count = self._count(request, tools=False)\n',
            '                count, ids = self.tokenize(request, tools=False)\n')
    replace('"messages": request, "input_tokens": count,\n',
            '"messages": request, "input_tokens": count, "input_token_ids": ids,\n'
            '                                  "context_ceiling": self.context,\n'
            '                                  "requested_output_tokens": self.summary_max_tokens,\n')
    replace('"max_tokens": summary_tokens}',
            '"max_tokens": summary_tokens, "combined_reserved_tokens": count + summary_tokens}', 2)
    replace('"input_tokens": count, "input_token_ids": ids,\n                              "max_tokens"',
            '"input_tokens": count, "input_token_ids": ids,\n'
            '                              "context_ceiling": self.context,\n'
            '                              "requested_output_tokens": self.summary_max_tokens,\n                              "max_tokens"')
    replace('input_limit = min(self.context - self.safety_margin - 512, 32768) if self.lab_exact_ceiling else self.context - self.safety_margin - 512',
            'input_limit = self.context - 1')
    replace('        if self.lab_exact_ceiling and count > 32768:\n'
            '            raise RuntimeError(f"Tokenized agent prompt ({count}) exceeds 32,768-token lab input ceiling")\n', '')
    replace('        if available < 512:\n'
            '            error = f"Tokenized prompt ({count}) leaves fewer than 512 output tokens in {self.context} context"',
            '        if available < 1:\n'
            '            error = f"Tokenized prompt ({count}) requires explicit compaction before dispatch in {self.context} context"')
    replace('{"event": "budget_error", "error": error}',
            '{"event": "compaction_required", "input_tokens": count, "context_ceiling": self.context, "error": error}')
    replace('"max_tokens": max_tokens, "temperature": self.temperature,',
            '"max_tokens": max_tokens, "requested_output_tokens": self.max_output_tokens,\n'
            '                      "context_ceiling": self.context, "combined_reserved_tokens": count + max_tokens,\n'
            '                      "temperature": self.temperature,')
    # Reverse in exact order: rejects changed seams and proves the original source is recoverable.
    restored = code
    for edit in reversed(edits):
        assert restored.count(edit['after']) == edit['occurrences'] if edit['after'] else True
        if not edit['after']:
            # The removed ceiling check is restored at its unique following statement.
            seam = '        available = self.context - count - self.safety_margin\n'
            assert restored.count(seam) == 1
            restored = restored.replace(seam, edit['before'] + seam)
        else:
            restored = restored.replace(edit['after'], edit['before'])
    assert restored.encode() == raw
    ast.parse(code)
    return code, {'source_sha256': SOURCE_SHA, 'contract_sha256': hashlib.sha256(contract_raw).hexdigest(),
                  'fork_sha256': hashlib.sha256(code.encode()).hexdigest(), 'edits': edits,
                  'exact_inverse_passed': True, 'activation': 'default_off',
                  'learner_32K_admission': 'HELD_PENDING_32K_ATTENTION_QUALIFICATION'}


def context_class():
    code, _ = source_fork()
    namespace = {'__name__': '_private_grpo_combined32K', '__file__': str(SOURCE)}
    exec(compile(code, str(SOURCE) + ':private32K', 'exec'), namespace)
    return namespace['ContextManager'], namespace


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare', action='store_true')
    args = parser.parse_args()
    if args.prepare:
        code, receipt = source_fork()
        prefix = Path(__file__).with_name('grpo-32k-context-resume-20261011-budget-')
        Path(str(prefix) + 'source-v1.py').write_text(code)
        Path(str(prefix) + 'patch-v1.json').write_text(json.dumps(receipt, indent=2) + '\n')
        print('SOURCE_FORK_EXACT_INVERSE_PASS; LEARNER_HELD')
    else:
        print('DEFAULT_OFF; use --prepare for source-only artifacts')
