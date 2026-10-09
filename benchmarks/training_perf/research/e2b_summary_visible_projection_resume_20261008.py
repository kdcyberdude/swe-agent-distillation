"""Prospective summary input protocol: original model-visible messages, no raw extra.

The durable trajectory and training density records remain untouched. This is
an auxiliary input protocol change, requiring real episode and quality checks.
It does not qualify or recover the failed original all-raw-character protocol.
"""
import copy
import hashlib
import json
from pathlib import Path

import e2b_offpolicy_parent_v4 as basis

HERE = Path(__file__).resolve().parent
BASIS_SHA = '39ade0a13ad9a396a0c9dbffbc1d3324e39652990fc133ed305e5b4cdd1626a6'
PREPARE = HERE.parents[2] / 'benchmarks/vendor/mini-swe-agent/src/minisweagent/models/litellm_model.py'
PREPARE_SHA = '6df4483bcdc9620b2f9d7f8bb1027a7fb9729b739976cbcf1a9d18fb58c48227'
HELPERS = {PREPARE: PREPARE_SHA,
           PREPARE.parent / 'utils/anthropic_utils.py': '1355c546d7d217502f4aeb5ba87513f55720f8d4d2c1247b8fc5d793078d170e',
           PREPARE.parent / 'utils/cache_control.py': 'edbb8952195d1d9dbef45ed7cad910a50b1cdec08175de74dbffc9414f3da5ba'}
ALLOWED = {'role', 'content', 'tool_calls', 'tool_call_id', 'function_call',
           'reasoning_content', 'provider_specific_fields', 'name', 'extra'}
CONTRACT = 'summary_original_prepare_messages_projection_v1'
SEAM = ('for offset, entry in enumerate(entries)], ensure_ascii=False)',
        'for offset, entry in enumerate(summary_projection(self, entries, source_begin))], ensure_ascii=False)')


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False).encode()).hexdigest()


def payload(entries, begin):
    return json.dumps([{'source_message_index': begin + index, 'message': entry}
                       for index, entry in enumerate(entries)], ensure_ascii=False)


def project(entries, prepare):
    """Call the actor's actual preparation; require that only extra disappears."""
    basis.require(all(basis.sha(path) == expected for path, expected in HELPERS.items()),
                  'Original model preparation source changed')
    before = digest(entries)
    basis.require(all(isinstance(entry, dict) and set(entry) <= ALLOWED
                      for entry in entries), 'Unknown message field requires a separate protocol review')
    projected = prepare(entries)
    expected = [{key: value for key, value in entry.items() if key != 'extra'}
                for entry in entries]
    basis.require(projected == expected and digest(entries) == before,
                  'Original model-visible fields changed or durable input mutated')
    return copy.deepcopy(projected)


def summary_projection(manager, entries, begin):
    projected = project(entries, manager.prepare_messages)
    raw_text, projected_text = payload(entries, begin), payload(projected, begin)
    manager._log('summary-projection-witness.jsonl', {
        'schema': CONTRACT, 'source_begin': begin, 'source_end': begin + len(entries),
        'raw_source_sha256': hashlib.sha256(raw_text.encode()).hexdigest(),
        'raw_source_characters': len(raw_text), 'raw_source_bytes': len(raw_text.encode()),
        'projected_source_sha256': hashlib.sha256(projected_text.encode()).hexdigest(),
        'projected_source_characters': len(projected_text),
        'projected_source_bytes': len(projected_text.encode()),
        'removed_field': 'extra', 'all_original_prepared_fields_conserved': True,
        'raw_records_rewritten': False, 'original_all_raw_character_contract_passed': False,
        'messages': [{'source_message_index': begin + index,
                      'raw_message_sha256': digest(raw), 'projected_message_sha256': digest(visible),
                      'conserved_field_names': list(visible),
                      'removed_extra_sha256': digest(raw['extra']) if 'extra' in raw else None}
                     for index, (raw, visible) in enumerate(zip(entries, projected))]})
    return projected


def context_source():
    basis.require(basis.sha(basis.__file__) == BASIS_SHA, 'Original context binder source changed')
    original = basis.context_source()
    before, after = SEAM
    basis.require(original.count(before) == 1, 'Unique incremental summary payload seam changed')
    changed = original.replace(before, after)
    basis.require(changed.replace(after, before) == original, 'Whole context source inverse changed')
    return changed


def context_class():
    scope = {'__name__': '_e2b_summary_visible_projection', '__file__': str(basis.CONTEXT),
             'summary_projection': summary_projection}
    exec(compile(context_source(), str(basis.CONTEXT) + ':explicit-summary-input-projection', 'exec'), scope)
    return scope['ContextManager']


def bind_runner(runner):
    basis.bind_runner(runner)
    # Original run_mini body uses this already-existing private context binding.
    runner.__dict__['_E2BContextManager'] = context_class()
