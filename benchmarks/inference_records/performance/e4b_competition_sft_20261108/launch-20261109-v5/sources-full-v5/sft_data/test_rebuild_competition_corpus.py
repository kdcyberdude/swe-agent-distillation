"""Restore published rationale without bypassing conversion or holdout gates."""
from copy import deepcopy
import hashlib

import pytest

from build_seed import normalize_messages
from rebuild_competition_corpus import restore
from test_adk_distillation import episode
from test_admission import PROTECTED


def fixture():
    original = episode()
    original['source'].update(repo='outside/project', instance_id='outside__project-1',
        source_file='fixture.parquet', source_sha256='f'*64,
        protocol_conversion_version='mini-bash-to-adk-v4',
        native_submission_normalization='patch-artifact-cleanup-v1')
    original['messages'][2]['reasoning_content'] = 'Inspect /testbed/file.py before changing it.'
    original['messages'][2]['tool_calls'][0]['function']['arguments']['command'] += '\ngit diff > patch.txt'
    raw = deepcopy(original['messages'])
    for message in raw:
        for call in message.get('tool_calls',[]):
            import json
            call['function']['arguments'] = json.dumps(call['function']['arguments'])
    item = dict(protocol='nvidia-mini-bash',revision='a'*40,sha256='f'*64)
    return original,dict(messages=raw),item


def test_rehydration_restores_reasoning_and_reapplies_terminal_cleanup():
    selected, raw, item = fixture()
    before = deepcopy((selected,raw))
    result = restore(selected,raw,item,'Native instructions',PROTECTED)
    assert (selected,raw) == before
    assert result['source']['protocol_conversion_version'] == 'mini-bash-to-adk-v5'
    assert 'submission_cleanup_action_index' in result['source']
    thought = result['messages'][2]
    assert thought['reasoning_content'].startswith('Inspect /workspace/file.py before changing it.')
    span = thought['reasoning_provenance'][0]
    assert span['source_sha256'] == hashlib.sha256(raw['messages'][2]['reasoning_content'].encode()).hexdigest()
    assert result['messages'][-1]['reasoning_content'] == 'Inspect the file.'


def test_restored_reasoning_passes_holdout_screen_before_conversion():
    selected, raw, item = fixture()
    raw['messages'][2]['reasoning_content'] = 'A forbidden reference to fastapi_5077.'
    with pytest.raises(ValueError,match='restored admission: eval_instance_id_in_messages'):
        restore(selected,raw,item,'Native instructions',PROTECTED)


def test_reasoning_normalizer_is_opt_in_for_historical_builders():
    _, raw, _ = fixture()
    assert 'reasoning_content' not in normalize_messages(raw['messages'])[2]
    assert normalize_messages(raw['messages'],preserve_reasoning=True)[2]['reasoning_content']
