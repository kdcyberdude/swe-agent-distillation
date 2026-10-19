"""Native Q/V replay admission and exact-audit protocol isolation."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import large_gspo_qv_reuse as candidate
from large_gspo_replay_compare import execution_receipts, source_comparison


def test_generation_and_changed_response_schedule_are_not_admitted():
    good = dict(qv_reuse=True, resident_learner=True, reuse_mlp=True, replay_groups=['x'],
                mode='pilot', pilot_updates=1, qat_actor_inference=False)
    for change in ({'qat_actor_inference': True}, {'replay_groups': []}, {'pilot_updates': 2},
                   {'reuse_mlp': False}, {'qv_reuse': False}):
        with pytest.raises(ValueError, match='one retained-group'):
            candidate.run({**good, **change}, None)


def test_source_audit_allows_only_the_isolated_qv_pair():
    original = dict(source_sha256={'/old/large_gspo_run.py': 'same'})
    changed = dict(source_sha256={'/new/large_gspo_run.py': 'same',
        '/new/large_gspo_qv_reuse.py': 'worker', '/new/large_sft_qv_reuse.py': 'binding'})
    assert source_comparison(original, changed)['protocol'] == 'qv_reuse'
    changed['source_sha256']['/new/large_sft_tail_checkpoint.py'] = 'unrelated'
    with pytest.raises(ValueError, match='Unexpected runtime'):
        source_comparison(original, changed)


def test_distinct_adapter_package_sources_remain_independently_pinned():
    paths = {f'/repo/grpo_workstation_lab/adapters/site{i}/sitecustomize.py': f'site{i}'
             for i in (1, 2)}
    original = dict(source_sha256=paths)
    changed = dict(source_sha256={**paths, '/new/large_gspo_qv_reuse.py': 'worker',
                                 '/new/large_sft_qv_reuse.py': 'binding'})
    assert source_comparison(original, changed)['protocol'] == 'qv_reuse'
    changed['source_sha256']['/repo/grpo_workstation_lab/adapters/site2/sitecustomize.py'] = 'changed'
    with pytest.raises(ValueError, match='Unexpected runtime'):
        source_comparison(original, changed)


def test_missing_sibling_consumption_is_rejected_even_with_unchanged_arithmetic():
    receipt = dict(restored=True, hits=1550, captured_tiles=1550, missed_tiles=0,
                   maximum_bytes=256*2**20, arithmetic_changed=False)
    execution_receipts({'gspo_qv_reuse': [receipt, receipt]}, 'qv_reuse')
    for field, value in [('hits', 0), ('captured_tiles', 1551), ('missed_tiles', 1),
                         ('maximum_bytes', 256*2**20+1), ('restored', False)]:
        with pytest.raises(ValueError, match='Two complete bounded'):
            execution_receipts({'gspo_qv_reuse': [receipt, {**receipt, field: value}]}, 'qv_reuse')
