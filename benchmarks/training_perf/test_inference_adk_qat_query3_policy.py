import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import inference_adk_qat_query3_policy as policy


def arguments(contexts=64, maximum=5):
    q = NS(shape=(320, 8, 512), dtype='torch.bfloat16', device='fixture-device')
    k = NS(shape=(100, 16, 1, 512), dtype='torch.bfloat16')
    v = NS(shape=k.shape, dtype=k.dtype)
    return dict(q=q, k=k, v=v, seqused_k=[100] * contexts,
                max_seqlen_q=maximum, window_size=(-1, -1), seq_threshold_3D=128)


def wrapped(monkeypatch, capability=(12, 0)):
    monkeypatch.setattr(policy, 'device_capability', lambda query: capability)
    calls = []
    def function(label):
        def call(**kwargs):
            calls.append((label, kwargs))
            return label
        return call
    return policy.wrap(function('native'), function('prefill'), function('query5'), function('query3')), calls


@pytest.mark.parametrize('capability', [(12, 0), (8, 9)])
@pytest.mark.parametrize('contexts', [63, 64, 85, 86, 113, 126, 127, 128, 129])
def test_measured_count_and_architecture_guards(monkeypatch, contexts, capability):
    forward, calls = wrapped(monkeypatch, capability)
    kwargs = arguments(contexts)
    selected = contexts in policy.QUALIFIED_CONTEXT_COUNTS and capability == (12, 0)
    assert forward(**kwargs) == ('query5' if selected else 'native')
    assert calls[-1][1]['q'] is kwargs['q']
    assert forward.query5_selected_calls == int(selected) and forward.selected_calls == 0
    assert forward.query5_shape_calls == ({contexts: 1} if selected else {})


@pytest.mark.parametrize('maximum', [1, 2, 3, 4, 17, 63, 64, 8192])
def test_existing_query_paths(monkeypatch, maximum):
    forward, _ = wrapped(monkeypatch)
    expected = 'prefill' if maximum >= 64 else 'native'
    assert forward(**arguments(maximum=maximum)) == expected
    assert forward.selected_calls == int(expected == 'prefill')
    assert forward.query5_selected_calls == 0


def test_local_and_witness_toggles(monkeypatch):
    forward, calls = wrapped(monkeypatch)
    local = dict(arguments(), window_size=(511, 0))
    assert forward(**local) == 'native' and calls[-1][1]['seq_threshold_3D'] == 0
    forward.query5_enabled = False
    assert forward(**arguments()) == 'native'
    assert forward(**arguments(maximum=64)) == 'prefill'
    forward.query5_enabled = True
    forward.enabled = False
    assert forward(**arguments()) == forward(**arguments(maximum=64)) == 'native'


@pytest.mark.parametrize('changed', ['dtype', 'head_shape', 'KV_shape'])
def test_schema_guards_precede_device_lookup(monkeypatch, changed):
    forward, _ = wrapped(monkeypatch)
    def unexpected(query):
        pytest.fail('Invalid schema reached the device query')
    monkeypatch.setattr(policy, 'device_capability', unexpected)
    kwargs = arguments()
    if changed == 'dtype':
        kwargs['q'].dtype = 'torch.float16'
    elif changed == 'head_shape':
        kwargs['q'].shape = (320, 16, 256)
    else:
        kwargs['v'].shape = (100, 16, 2, 512)
    assert forward(**kwargs) == 'native'


def test_original_q5_guard_matches_independently_audited_shortlist():
    root = Path(__file__).resolve().parents[2]
    path = root / 'benchmarks/inference_records/performance/e2b_qat_20261017/preparation/query5_range_v346/shortlist_v348.json'
    result = json.loads(path.read_text())
    assert result['operation_gate_passed'] and result['complete_numerical_gate_passed']
    assert tuple(result['qualified_context_counts']) == policy.QUALIFIED_CONTEXT_COUNTS
