"""Materialize these q3 dispatch checks only after independent operation closure."""
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest


def installed(monkeypatch, capability):
    import inference_adk_qat_query3_policy as policy
    monkeypatch.setattr(policy, 'device_capability', lambda query: capability)
    calls = []
    def function(name):
        def call(**kwargs):
            calls.append((name, kwargs))
            return name
        return call
    return policy, policy.wrap(*(function(name) for name in ('native','prefill','query5','query3'))), calls


def arguments(contexts, maximum=3):
    q = NS(shape=(3*contexts,8,512), dtype='torch.bfloat16', device='fixture')
    k = NS(shape=(100,16,1,512), dtype='torch.bfloat16')
    v = NS(shape=k.shape, dtype=k.dtype)
    return dict(q=q,k=k,v=v,seqused_k=[100]*contexts,max_seqlen_q=maximum,
                window_size=(-1,-1),seq_threshold_3D=128)


@pytest.mark.parametrize('capability', [(12,0),(8,9),(9,0)])
@pytest.mark.parametrize('contexts', [1,63,64,80,94,95,107,116,117,125,126,128,129])
def test_architecture_and_context_boundary(monkeypatch, capability, contexts):
    policy, forward, calls = installed(monkeypatch, capability)
    values = arguments(contexts)
    selected = contexts in policy.QUALIFIED_QUERY3_COUNTS.get(capability, ())
    assert forward(**values) == ('query3' if selected else 'native')
    assert calls[-1][1]['q'] is values['q']
    assert forward.query3_selected_calls == int(selected)
    assert forward.query3_shape_calls == ({contexts:1} if selected else {})
    assert forward.query5_selected_calls == forward.selected_calls == 0


def test_local_precision_shape_and_disabled_fallbacks(monkeypatch):
    policy, forward, calls = installed(monkeypatch, (12,0))
    contexts = policy.QUALIFIED_QUERY3_COUNTS[(12,0)][0]
    for field in ('dtype','shape','local','disabled','prefill_disabled','queries'):
        values = arguments(contexts)
        forward.enabled = forward.query3_enabled = True
        if field == 'dtype': values['q'].dtype = 'torch.float16'
        elif field == 'shape': values['q'].shape = (3*contexts,16,256)
        elif field == 'local': values['window_size'] = (511,0)
        elif field == 'disabled': forward.query3_enabled = False
        elif field == 'prefill_disabled': forward.enabled = False
        elif field == 'queries': values['max_seqlen_q'] = 2
        assert forward(**values) == 'native'
        assert calls[-1][1]['q'] is values['q']
        if field == 'local': assert calls[-1][1]['seq_threshold_3D'] == 0
    assert forward.query3_selected_calls == 0


def test_q3_counts_match_independent_shortlist():
    import inference_adk_qat_query3_policy as policy
    root = Path(__file__).resolve().parents[2]
    path = root/'benchmarks/inference_records/performance/e2b_qat_20261017/preparation/query3_M32_range_v502_cache/shortlist_v502_cache.json'
    selected = json.loads(path.read_text())
    assert selected['operation_qualified'] and not selected['serving_trial_admitted']
    assert selected['threshold_native_over_candidate'] == 1.10
    assert selected['both_warm_and_evicted_required'] and selected['count128_requires_both_cohorts']
    assert {cap:tuple(selected['qualified_context_counts'][arch]) for cap,arch in
            [((12,0),'sm120'),((8,9),'sm89')]} == policy.QUALIFIED_QUERY3_COUNTS
