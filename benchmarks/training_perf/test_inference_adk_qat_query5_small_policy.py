from types import SimpleNamespace as NS

import pytest

import inference_adk_qat_query5_small_policy as policy


def inputs():
    tensor = lambda shape: NS(shape=shape, dtype='torch.bfloat16')
    return dict(max_seqlen_q=5, window_size=(-1, -1), seqused_k=[31485] * 24,
        q=tensor((120, 8, 512)), k=tensor((47256, 16, 1, 512)),
        v=tensor((47256, 16, 1, 512)), sentinel=object())


def test_exact_qualified_shape_forwards_every_input_and_records_selected_call(monkeypatch):
    monkeypatch.setattr(policy, 'device_capability', lambda q: (12, 0))
    seen, result = [], object()
    call = policy.wrap(lambda **kw: pytest.fail('Unexpected fallback'), lambda **kw: seen.append(kw) or result)
    original = inputs()
    assert call(**original) is result
    assert seen == [original] and call.split2_selected_calls == 1


@pytest.mark.parametrize('change', ['architecture', 'contexts', 'queries', 'window', 'padding', 'head', 'dtype', 'KV'])
def test_every_undeclared_case_keeps_the_complete_native_fallback(monkeypatch, change):
    monkeypatch.setattr(policy, 'device_capability', lambda q: (8, 9) if change == 'architecture' else (12, 0))
    data = inputs()
    if change == 'contexts': data['seqused_k'] = [31485] * 16
    if change == 'queries': data['max_seqlen_q'] = 4
    if change == 'window': data['window_size'] = (511, 0)
    if change == 'padding': data['q'].shape = (128, 8, 512)
    if change == 'head': data['q'].shape = (120, 8, 256)
    if change == 'dtype': data['k'].dtype = 'torch.float16'
    if change == 'KV': data['v'].shape = (47255, 16, 1, 512)
    seen, result = [], object()
    native = lambda **kw: seen.append(kw) or result
    call = policy.wrap(native, lambda **kw: pytest.fail('Must preserve native path'))
    assert call(**data) is result
    assert seen == [data] and call.split2_selected_calls == 0 and call.native_fallback is native
