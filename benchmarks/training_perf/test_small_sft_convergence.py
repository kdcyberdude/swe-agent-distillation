"""CPU guards for the15-minute notebook study and useful-work accounting."""
import importlib.util
import json
from pathlib import Path
import sys

import pytest

HERE = Path(__file__).parent/'small_sft_convergence'


def module(name):
    spec = importlib.util.spec_from_file_location('small_notebook_'+name, HERE/(name+'.py'))
    value = importlib.util.module_from_spec(spec)
    old = sys.path.copy()
    # Make the cohort's sibling protocol available without polluting other tests.
    saved = sys.modules.pop('protocol', None)
    sys.path.insert(0, str(HERE))
    try:
        spec.loader.exec_module(value)
    finally:
        sys.path[:] = old
        sys.modules.pop('protocol', None)
        if saved is not None:
            sys.modules['protocol'] = saved
    return value


def test_pinned_notebook_and_shared_schedule():
    p = module('protocol')
    source = Path('/alex/gemma_swe_artifacts/small_sft_convergence_20261014/upstream/Gemma4_(E2B)-Text.ipynb')
    literal = p.notebook_config(source)
    values = p.configuration(source, '/unused')
    assert literal['max_steps'] == 60 and values['max_steps'] == 10000
    assert p.TRAIN_SECONDS == 900
    assert {k:v for k,v in literal.items() if k != 'max_steps'}.items() <= values.items()
    assert p.configuration(source, '/unused', True)['max_steps'] == 60


def test_stop_requires_training_duration():
    p = module('protocol')
    plan = dict(pilot_steps=0, prior_training_seconds=0., segment_seconds=900)
    assert not p.finished(plan, 100, 899.9)
    assert p.finished(plan, 101, 900.)
    assert p.boundary(0) == 600 and p.boundary(601) == 1200


@pytest.mark.parametrize('length,window', [(3,3),(7,3),(8,512)])
def test_attention_pair_count(length, window):
    a = module('arithmetic')
    spec = dict(projection_flops_per_input_token=10, head_flops_per_target_token=20,
        layers=['sliding_attention'], window=window, heads=2, local_dim=4)
    pairs = sum(min(i+1, window) for i in range(length))
    assert a.useful_flops(spec, [length], 2) == 10*length+40+12*2*4*pairs


def test_ledger_shared_kv_and_rank():
    a = module('arithmetic')
    root = HERE.parents[2]
    config = json.loads((root/'models/gemma-4-E2B-it/config.json').read_text())
    prefix = 'base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_'
    inventory = [dict(name=prefix+'A.default.weight', shape=[8,1536]),
                 dict(name=prefix+'B.default.weight', shape=[2048,8])]
    ledger = a.recipe(config, inventory)
    assert ledger['active_dense_bf16_tflops'] == 209.5
    assert ledger['reserved_dense_bf16_tflops'] == pytest.approx(1124.1)
    assert a.useful_flops(ledger, [100,200], 30) == a.useful_flops(ledger,[200,100],30)
    inventory[0]['shape'][0] = 32
    with pytest.raises(ValueError, match='rank8'):
        a.recipe(config, inventory)


def test_mask_guard_rejects_padding_bias_and_future_attention():
    import torch
    o = module('optimized')
    ids = torch.arange(6)
    mask = ((ids[:,None] >= ids[None,:]) & (ids[:,None]-ids[None,:] < 3))[None,None]
    assert o.plain_mask(torch, mask, 6, 3, 'cpu')
    floating = torch.where(mask, 0., -torch.inf)
    assert o.plain_mask(torch, floating, 6, 3, 'cpu')
    assert not o.plain_mask(torch, None, 6, 3, 'cpu')
    assert not o.plain_mask(torch, mask.expand(2,-1,-1,-1), 6, 3, 'cpu')
    wrong = mask.clone(); wrong[0,0,0,1] = True
    assert not o.plain_mask(torch, wrong, 6, 3, 'cpu')
    floating[0,0,2,1] = .5
    assert not o.plain_mask(torch, floating, 6, 3, 'cpu')


def test_oracle_matches_autograd_on_shared_heads():
    import torch
    # oracle's protocol is local and must not capture another cohort's module.
    protocol = module('protocol')
    old = sys.modules.get('protocol')
    sys.modules['protocol'] = protocol
    try:
        o = module('oracle')
    finally:
        if old is None:
            del sys.modules['protocol']
        else:
            sys.modules['protocol'] = old
    torch.manual_seed(8)
    q = torch.randn(1,8,7,4,dtype=torch.float64,requires_grad=True)
    k = torch.randn(1,1,7,4,dtype=torch.float64,requires_grad=True)
    v = torch.randn_like(k, requires_grad=True)
    upstream = torch.randn(1,7,8,4,dtype=torch.float64)
    ids = torch.arange(7)
    mask = (ids[:,None] >= ids[None,:]) & (ids[:,None]-ids[None,:] < 3)
    y = ((q@k.transpose(-1,-2)).masked_fill(~mask,-torch.inf).softmax(-1)@v).transpose(1,2)
    grads = torch.autograd.grad(y,(q,k,v),upstream)
    expected = o.reference(torch,q.detach(),k.detach(),v.detach(),upstream,3,dtype=torch.float64)
    for name, value in zip(('Y','dQ','dK','dV'), (y,*grads)):
        torch.testing.assert_close(value, expected[name], rtol=1e-12, atol=1e-12)


def test_energy_query_brackets_and_reset():
    r = module('readout')
    rows = [dict(energy_before_monotonic=t-.01,energy_after_monotonic=t+.01,
                 energy_millijoules=t*1000) for t in range(7)]
    result = r.energy_bounds(rows,.5,5.5)
    assert result == dict(lower_joules=4.,upper_joules=6.)
    rows[3]['energy_millijoules'] = 0
    with pytest.raises(ValueError,match='reset'):
        r.energy_bounds(rows,.5,5.5)


def test_useful_work_does_not_interpolate_boundary_updates():
    r = module('readout')
    steps=[dict(step=i+1,start_monotonic=i*3,end_monotonic=(i+1)*3) for i in range(3)]
    inputs=[dict(step=i,useful_matrix_flops_estimate=100) for i in range(3)]
    result=r.work_bounds(steps,inputs,2.,7.,1.)
    assert result['lower_flops'] == 100 and result['upper_flops'] == 300


def test_byte_bounds_enclose_edges_and_reject_gaps():
    r=module('readout')
    alignment=dict(offset_min_cpu_minus_monotonic_ns=0,offset_max_cpu_minus_monotonic_ns=0)
    rows=[dict(start_cpu_ns=i*10**9,end_cpu_ns=(i+1)*10**9,
               metric_values_bytes=[1,2,3,4,5]) for i in range(5)]
    result=r.byte_bounds(rows,alignment,1.5,3.5)
    assert result['lower_bytes'] == [1,2,3,4,5]
    assert result['upper_bytes'] == [3,6,9,12,15]
    rows[2]['start_cpu_ns'] += 1
    with pytest.raises(ValueError,match='gap'):
        r.byte_bounds(rows,alignment,1.5,3.5)


def test_quality_bootstrap_and_masks():
    r=module('readout')
    a=dict(rows=[dict(source_index=i,target_tokens=5,nll_sum=10.) for i in range(128)])
    b=dict(rows=[dict(source_index=i,target_tokens=5,nll_sum=10.1) for i in range(128)])
    result=r.paired_quality(a,b,draws=100)
    assert not result['noninferior'] and result['candidate_minus_baseline_nll'] == pytest.approx(.02)
    b['rows'][0]['target_tokens']=6
    with pytest.raises(ValueError,match='masks'):
        r.paired_quality(a,b,draws=10)


def test_comparison_rejects_different_data_and_keeps_hardware_denominators():
    import copy
    r=module('readout')
    monitor=[dict(kind='monitor',step=i,training_seconds=t,response_nll=2.-i*.1,
                  rows=[dict(source_index=j,target_tokens=5,nll_sum=10.-i*.5) for j in range(32)])
             for i,t in enumerate((0,600,900))]
    final=dict(kind='qualification',response_nll=1.8,
               rows=[dict(source_index=j,target_tokens=5,nll_sum=9.) for j in range(1000,1256)])
    arm=dict(initial_adapter_sha256='a',train_corpus_sha256='b',validation_corpus_sha256='c',
        gpu_uuids=['GPU-test'],reserved_gpu_uuids=['GPU-test'],versions={},actual_global_batch=4,
        trainable_inventory=[],arithmetic=dict(active_dense_bf16_tflops=209.5,reserved_dense_bf16_tflops=1124.1),
        effective_configuration=dict(output_dir='/a',max_steps=10000),training_seconds=900.,
        training_inputs=[dict(sha256='x',input_tokens=100,target_tokens=50,useful_matrix_flops_estimate=1000)],
        steps=[dict(new_gradient_update=True)],whole_worker_energy=dict(test=dict(lower_joules=20.,upper_joules=21.)),
        evaluations=monitor+[final])
    candidate=copy.deepcopy(arm)
    candidate['effective_configuration']['output_dir']='/b'
    result=r.compare(arm,candidate)
    assert result['pilot_quality_passed'] and result['update_rate_ratio'] == 1.
    summary=result['summary']['baseline']
    assert summary['average_useful_active_mfu_pct'] > summary['average_useful_reserved_mfu_pct']
    candidate['training_inputs'][0]['sha256']='different'
    with pytest.raises(ValueError,match='stream'):
        r.compare(arm,candidate)
