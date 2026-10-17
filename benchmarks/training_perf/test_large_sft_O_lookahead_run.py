from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_O_lookahead_run as candidate


def test_reverse_visitation_prepares_each_O_once_before_attention_and_keeps_two_pending(monkeypatch):
    pending=set();order=[];peak=[0]
    weights=SimpleNamespace(cursor=SimpleNamespace(stage='recompute'),failed=False)
    manager=SimpleNamespace(prefetch=lambda layer:order.append(('root',layer)))
    def prefetch(layer):
        assert layer not in pending
        pending.add(layer);peak[0]=max(peak[0],len(pending));order.append(('O',layer))
    state=SimpleNamespace(manager=manager,weights=weights,pending_O=pending,prefetch_O=prefetch)
    monkeypatch.setattr(candidate.upstream.cache,'ACTIVE',state)
    layers=[]
    for index in range(60):
        def forward(value,_index=index):
            assert _index in pending
            pending.remove(_index);order.append(('consume',_index))
            return value+1
        layers.append(SimpleNamespace(forward=forward))
    policy=SimpleNamespace(text_model=SimpleNamespace(layers=layers));original=[x.forward for x in layers]
    with candidate.scoped():
        with candidate.upstream.cache._root_layers(policy,weights,manager):
            for index in reversed(range(60)):assert layers[index].forward(3)==4
        assert [x.forward for x in layers]==original
    assert not pending and peak[0]==2
    assert [i for kind,i in order if kind=='O']==list(reversed(range(60)))
    assert [i for kind,i in order if kind=='root']==list(reversed(range(59)))
    assert order[:4]==[('O',59),('root',58),('O',58),('consume',59)]


def test_scope_restores_original_class_and_callback_after_failure():
    module=candidate.upstream.cache;original=module.Cache,module._root_layers
    with pytest.raises(RuntimeError,match='retained failure'):
        with candidate.scoped():raise RuntimeError('retained failure')
    assert (module.Cache,module._root_layers)==original
