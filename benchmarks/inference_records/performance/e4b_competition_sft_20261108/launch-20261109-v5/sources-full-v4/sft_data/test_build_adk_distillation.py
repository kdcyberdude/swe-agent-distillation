"""Admission and teacher identity checks for the bounded ADK corpus."""
from copy import deepcopy

import pytest

from build_adk_distillation import source_rejection, source_rows, unique_tasks


def record():
    return dict(resolved=1, language='python', license='MIT', repo='example/library',
                metadata={'teacher_model': {'name': 'Qwen3.8-Flash-Next',
                          'reasoning_effort': 'xhigh'}})


def test_requires_the_pinned_teacher_and_actual_success_label():
    row = record()
    assert source_rejection(row, 'Qwen3.8-Flash-Next', 'xhigh', {'rich'}) is None
    for key, value, expected in [('resolved', -1, 'not_resolved'),
                                  ('language', 'javascript', 'not_python'),
                                  ('license', 'unknown', 'repository_license'),
                                  ('repo', 'mirror/rich', 'evaluation_repository')]:
        candidate = deepcopy(row)
        candidate[key] = value
        assert source_rejection(candidate, 'Qwen3.8-Flash-Next', 'xhigh', {'rich'}) == expected
    row['metadata']['teacher_model']['name'] = 'unidentified'
    assert source_rejection(row, 'Qwen3.8-Flash-Next', 'xhigh', set()) == 'teacher_mismatch'
    row = record()
    row['metadata']['teacher_model']['reasoning_effort'] = 'low'
    assert source_rejection(row, 'Qwen3.8-Flash-Next', 'xhigh', set()) == 'reasoning_effort_mismatch'


def test_task_deduplication_is_not_trajectory_deduplication():
    rows = [{'source': {'repo': 'OWNER/Library', 'instance_id': 'task-1', 'record_id': 'a'}},
            {'source': {'repo': 'owner/library', 'instance_id': 'task-1', 'record_id': 'b'}},
            {'source': {'repo': 'owner/library', 'instance_id': 'task-2', 'record_id': 'c'}}]
    selected, duplicates = unique_tasks(rows)
    assert [row['source']['record_id'] for row in selected] == ['a', 'c']
    assert duplicates == 1


def test_parquet_reader_projects_teacher_identity_without_privileged_metadata(tmp_path):
    pa = pytest.importorskip('pyarrow')
    import pyarrow.parquet as pq

    item = record() | dict(instance_id='external-task', trajectory_id='external-trajectory', messages=[])
    item['metadata']['reference_patch'] = {'patch': 'PRIVILEGED_FIXTURE_CANARY'}
    item['metadata']['model_patch'] = {'patch': 'MODEL_PATCH_FIXTURE_CANARY'}
    path = tmp_path / 'fixture.parquet'
    pq.write_table(pa.Table.from_pylist([item]), path)
    [(projected, name)] = list(source_rows([(path, 'fixture-source')]))
    assert name == 'fixture-source'
    assert projected['metadata'] == {'teacher_model': record()['metadata']['teacher_model']}
    assert source_rejection(projected, 'Qwen3.8-Flash-Next', 'xhigh', set()) is None
