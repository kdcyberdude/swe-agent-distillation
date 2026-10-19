import copy
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import inference_adk_qat_fast_prefill_witness as witness


def phases():
    rows = [dict(case=name, cap=cap, temperature=temp, top_p=p, seed=42,
        prompt_tokens=12344, output_token_ids=[1], generated_tokens=1,
        finish_reason='stop', cached_tokens=0) for name, cap, temp, p in witness.CASES]
    return [dict(responses=copy.deepcopy(rows)) for _ in range(3)]


def test_constructor_only_changes_fast_prefill_between_phases():
    native = witness.options('/reference/assistant', False)
    fast = witness.options('/reference/assistant', True)
    assert fast == native | dict(kv_sharing_fast_prefill=True)
    assert native['max_model_len'] == 32768 and native['enforce_eager']
    assert native['dtype'] == 'bfloat16' and native['max_num_batched_tokens'] == 8192
    assert native['speculative_config'] == dict(method='mtp', model='/reference/assistant',
        num_speculative_tokens=4, quantization=None, rejection_sample_method='standard')
    assert 'scheduler_cls' not in native


def test_cache_identity_is_descriptive():
    rows = phases()
    rows[1]['responses'][0]['cached_tokens'] = 100
    result = witness.compare(rows)
    assert result['passed'] and not result['cases'][0]['cached_tokens_equal']


@pytest.mark.parametrize('field,value', [('output_token_ids', [2]), ('finish_reason', 'length'),
    ('cap', 127), ('temperature', .1), ('prompt_tokens', 12000)])
def test_candidate_difference_fails(field, value):
    rows = phases()
    rows[1]['responses'][0][field] = value
    result = witness.compare(rows)
    assert not result['passed'] and result['native_repeat_passed']
    assert result['failure_category'] == 'candidate_output_or_stop_difference'


def test_native_repeat_is_independent():
    rows = phases()
    rows[2]['responses'][0]['output_token_ids'] = [2]
    result = witness.compare(rows)
    assert not result['passed'] and result['candidate_passed']
    assert result['failure_category'] == 'native_repeat_unstable'


@pytest.mark.parametrize('missing', ['phase', 'response'])
def test_incomplete_evidence_fails(missing):
    rows = phases()
    rows.pop() if missing == 'phase' else rows[1]['responses'].pop()
    with pytest.raises(ValueError):
        witness.compare(rows)


@pytest.mark.parametrize('gpu', [0, 2])
def test_actual_host_command_has_only_owned_overlay_mount(tmp_path, monkeypatch, gpu):
    from gpu_queue import UUIDS
    overlay = tmp_path / 'overlay.py'
    overlay.write_text('# CPU fixture, never imported\n')
    spec = dict(gpu=gpu, model='/CPU-model', capture='/CPU-capture', reference='/CPU-reference',
        work=str(tmp_path / 'work'), container='CPU-only-fast-prefill-fixture',
        overlay=str(overlay), overlay_sha256=hashlib.sha256(overlay.read_bytes()).hexdigest(),
        overlay_destination='/usr/local/lib/python3.12/dist-packages/vllm/config/vllm.py',
        source_sha256={str(Path(witness.__file__)): witness.runner.sha(witness.__file__)})
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', UUIDS[gpu])
    calls = []
    def no_execution(command, **kwargs):
        calls.append(command)
        if command[:2] == ['docker', 'run']:
            assert command[command.index('--gpus') + 1] == 'device=' + UUIDS[gpu]
            mount = f'type=bind,src={overlay},dst={spec["overlay_destination"]},readonly'
            assert command.count(mount) == 1
            assert command[command.index('--memory') + 1] == '22g' and kwargs['timeout'] == 380
            assert '/code/inference_adk_qat_fast_prefill_witness.py' in command
            result = Path(spec['work']) / 'results'
            result.mkdir()
            (result / 'results.json').write_text(json.dumps(dict(passed=True, GPU_UUID=UUIDS[gpu])))
        else:
            assert command == ['docker', 'rm', '-f', spec['container']]
        return NS(returncode=0)
    monkeypatch.setattr(witness.runner.subprocess, 'run', no_execution)
    output = tmp_path / 'output'
    witness.run(spec, output)
    assert len(calls) == 2
    assert json.loads((output / 'launch.json').read_text())['command'] == calls[0]
