import json
from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_ans_current_device_root_cache as cache
from benchmarks.training_perf import large_sft_shift20_partial_worker as core
from benchmarks.training_perf import large_sft_shift20_partial_stage as worker


@pytest.mark.parametrize('raises',[False,True])
def test_constructor_qualified_backend_restores_every_root_binding(raises):
    base=cache.parent.parent.base
    before=(cache.parent.records,cache.parent.parent.records,cache.parent.parent.parent.records.Backend,
        base.host_fields,base.cache.Cache.put,base.Roots.read_encoded)
    proof={}
    try:
        with cache.binding({}) as proof:
            assert cache.parent.parent.parent.records.Backend is cache.current.Backend
            assert base.BOUND and 'down' in dict(base.host_fields(9,13,True))
            if raises:raise RuntimeError('stage failure')
    except RuntimeError:assert raises
    assert proof['current_device_backend_source_restored']
    assert before==(cache.parent.records,cache.parent.parent.records,cache.parent.parent.parent.records.Backend,
        base.host_fields,base.cache.Cache.put,base.Roots.read_encoded)
    assert not base.BOUND


@pytest.mark.parametrize('card',[0,3])
def test_one_cache_site_is_restored_with_native_scope_identity_on_failure_and_success(card):
    plan=dict(physical_gpu=card,selected_layer_indices=list(range(*core.parent.STAGES[card])))
    original=core.stage.pipeline.GPU_MLP
    for raises in (False,True):
        try:
            with core.selection(plan) as proof:
                assert sorted(set(core.stage.pipeline.GPU_MLP)&set(plan['selected_layer_indices']))==core.PARTIAL[card]
                assert set(core.stage.pipeline.GPU_MLP)-set(original)=={core.SITES[card]}
                if raises:raise RuntimeError('candidate failure')
        except RuntimeError:assert raises
        assert core.stage.pipeline.GPU_MLP is original and proof['restored']


@pytest.mark.parametrize('card,cap,indices',[(0,28,range(9,21)),(3,22,range(21,29))])
def test_original_stage_cap_and_actual_external_kv_determine_stricter_quota(tmp_path,card,cap,indices):
    state={};total=(32 if card==0 else 24)*2**30
    def setter(fraction,device=None):state['fraction']=fraction
    torch=SimpleNamespace(cuda=SimpleNamespace(set_per_process_memory_fraction=setter,
        get_per_process_memory_fraction=lambda device=None:state['fraction'],
        get_device_properties=lambda device=None:SimpleNamespace(total_memory=total)))
    memory=SimpleNamespace(slots=lambda _:40,PAGE=2**20)
    expected=cap*2**30-sum(i%6==5 for i in indices)*40*8*memory.PAGE
    def run(plan,output):
        torch.cuda.set_per_process_memory_fraction(expected/total)
        (output/'result.json').write_text(json.dumps(dict(complete=True)))
    fake=SimpleNamespace(stage=SimpleNamespace(parent=SimpleNamespace(mixed=SimpleNamespace(memory=memory))),
        run=run,base=SimpleNamespace(read=lambda p:json.loads(p.read_text()),write=lambda p,v:p.write_text(json.dumps(v))))
    plan=dict(GPU_cap_bytes=cap*2**30,selected_layer_indices=list(indices),mixed_case=dict(page_mapping=[]))
    worker.guarded_worker(torch,fake,plan).run(plan,tmp_path)
    proof=json.loads((tmp_path/'result.json').read_text())['Torch_quota_rounding_margin']
    assert proof['source_restored'] and proof['calls'][0]['original_requested_bytes']==expected
    assert proof['calls'][0]['lowered_requested_bytes']==expected-32*2**20
    assert torch.cuda.set_per_process_memory_fraction is setter


def test_native_runtime_and_all_exact_root_gradient_checks_are_preserved():
    assert core.native_run.__code__ is core.parent.run.__code__
    changed=worker.source()
    assert 'import large_sft_shift20_partial_worker as worker' in changed
    assert 'import large_sft_ans_current_device_root_cache as anchors' in changed
    assert 'worker=_guarded_worker(torch,worker,plan)' in changed
    assert 'with anchors.binding(plan,debug=True)' in changed
    assert 'torch.equal(x.view(torch.int16),y.view(torch.int16))' in changed
    assert "sum(r['root_byte_hash_checks'] for r in binding['contexts'])==_root_checks(plan)" in changed
