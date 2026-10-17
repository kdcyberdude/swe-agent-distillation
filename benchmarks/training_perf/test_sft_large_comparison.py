"""Contract checks for the new duration and a common native/Unsloth initializer."""
import importlib.util
import json
from pathlib import Path
import sys

import pytest
import torch
from benchmarks.training_perf.sft_large_comparison import common

HERE = Path(__file__).resolve().parent


def test_actual_fixture_and_initializer(tmp_path):
    config = json.loads((HERE.parents[1]/'models/gemma-4-31b-it-qat-w4a16-ct/config.json').read_text())['text_config']
    initial = common.adapter_initial(torch, config)
    assert common.adapter_digest(initial.values()) == common.INITIAL_SHA
    path = HERE/'research/e2b-sft-32k-context-resume-20261011-long-31b-v1.json'
    value = common.fixture(path)
    assert sum(common.LENGTHS) == value['global_input_tokens']
    value['examples'][0]['loss_start'] += 1
    changed = tmp_path/'fixture.json'; changed.write_text(json.dumps(value))
    with pytest.raises(ValueError, match='denominator'):
        common.fixture(changed)


def test_duration_adapter_has_same_global_clock():
    spec = importlib.util.spec_from_file_location('sft_large_native900', HERE/'sft_large_comparison/native.py')
    native = importlib.util.module_from_spec(spec); spec.loader.exec_module(native)
    retained = __import__('baseline32k-large-SFT600-observer-query600-worker-v1')
    original = retained.Bridge
    try:
        native.bridge900()
        assert retained.Bridge is not original
        values = retained.Bridge.ingress.__code__.co_consts
        assert 900 in values and 600 not in values
        assert native.base.validate_plan is native.ORIGINAL_VALIDATE
    finally:
        retained.Bridge = original


def test_global_token_mean_matches_six_rank_weighting():
    counts = [436, 1396, 47, 44, 40, 64]
    generator = torch.Generator().manual_seed(19)
    losses = [torch.randn(n, dtype=torch.float64, generator=generator, requires_grad=True) for n in counts]
    unsloth = sum(row.mean()*(len(row)/2027) for row in losses)
    native = sum(-(-row).sum()*6/2027 for row in losses)/6
    a = torch.autograd.grad(unsloth, losses, retain_graph=True)
    b = torch.autograd.grad(native, losses)
    torch.testing.assert_close(unsloth, native, atol=1e-15, rtol=1e-14)
    for x, y in zip(a, b):
        torch.testing.assert_close(x, y, atol=1e-15, rtol=1e-14)


def test_useful_work_matches_retained_native_flops():
    from safetensors import safe_open
    model = HERE.parents[1]/'models/gemma-4-31b-it-qat-w4a16-ct'
    config = json.loads((model/'config.json').read_text())['text_config']
    shapes = {}
    with safe_open(model/'model.safetensors', framework='pt') as reader:
        for key in reader.keys():
            if key.startswith('model.language_model.layers.') and key.endswith('.weight_shape'):
                shapes[key.removesuffix('.weight_shape')] = reader.get_tensor(key).tolist()
    assert len(shapes) == 410
    # Compare the shared estimator with actual retained worker arithmetic, not
    # an implementation-shaped formula copied into this test.
    job = HERE.parents[1]/'benchmarks/results/training_perf/gpu_queue/jobs/sft20-QKV-global-norm-sustained600-quality5-v2/worker'
    data = common.fixture(HERE/'research/e2b-sft-32k-context-resume-20261011-long-31b-v1.json')
    for rank, row in enumerate(data['examples']):
        report = json.loads((job/f'rank{rank}.result.json').read_text())['arithmetic']
        assert common.useful(config, shapes, len(row['input_ids']), row['target_tokens']) == report['useful_model_training_flops_estimate']


def test_readout_straddles_are_bounds_not_completed_work():
    from benchmarks.training_perf.sft_large_comparison import readout as reader
    event = dict(flops=100,start_min=50,start_max=51,end_min=70,end_max=71)
    whole = reader.flops([event],0,120)
    partial = reader.flops([event],0,60)
    outside = reader.flops([event],80,120)
    assert whole['useful_flops_estimate'] == whole['useful_flops_lower'] == whole['useful_flops_upper'] == 100
    assert partial['useful_flops_lower'] == 0 and partial['useful_flops_upper'] == 100
    assert 0 < partial['useful_flops_estimate'] < 100
    assert not any(outside.values())


def test_old_600s_receipt_cannot_be_relabeled_900s():
    from benchmarks.training_perf.sft_large_comparison import readout as reader
    job = HERE.parents[1]/'benchmarks/results/training_perf/gpu_queue/jobs/sft20-QKV-global-norm-sustained600-quality5-v2'
    _, _, plan = reader.source_join(job)
    with pytest.raises(ValueError,match='900|ingress'):
        reader.native(job,plan)


def test_placement_covers_actual_checkpoint_and_all_six_text_devices():
    from safetensors import safe_open
    from benchmarks.training_perf.sft_large_comparison import prepare_unsloth as module
    mapping=module.device_placement()
    model=HERE.parents[1]/'models/gemma-4-31b-it-qat-w4a16-ct/model.safetensors'
    with safe_open(model,framework='pt') as reader:
        assert all(any(key==stem or key.startswith(stem+'.') for stem in mapping) for key in reader.keys())
    assert set(mapping[f'model.language_model.layers.{i}'] for i in range(60)) == set(range(6))


def test_attention_mask_alignment_preserves_values_and_gradients():
    from benchmarks.training_perf.sft_large_comparison import attention as module
    n=37
    mask=torch.arange(n)[None,:]<=torch.arange(n)[:,None]
    bias=torch.zeros((1,1,n,n),dtype=torch.float64).masked_fill(~mask,-torch.inf)
    candidate=module.aligned(torch,bias)
    assert candidate.stride(-2)%4==0
    torch.testing.assert_close(candidate,bias,atol=0,rtol=0)
    operands=[torch.randn(1,2,n,16,dtype=torch.float64,requires_grad=True) for _ in range(3)]
    a=torch.nn.functional.scaled_dot_product_attention(*operands,attn_mask=bias,scale=1.)
    b=torch.nn.functional.scaled_dot_product_attention(*operands,attn_mask=candidate,scale=1.)
    torch.testing.assert_close(a,b,atol=0,rtol=0)
    go=torch.randn_like(a)
    ga=torch.autograd.grad(a,operands,go,retain_graph=True);gb=torch.autograd.grad(b,operands,go)
    for x,y in zip(ga,gb):torch.testing.assert_close(x,y,atol=0,rtol=0)


def test_gqa_expansion_preserves_forward_and_all_input_gradients():
    q=torch.randn(1,4,17,16,dtype=torch.float64,requires_grad=True)
    k=torch.randn(1,2,17,16,dtype=torch.float64,requires_grad=True)
    v=torch.randn_like(k,requires_grad=True)
    a=torch.nn.functional.scaled_dot_product_attention(q,k,v,is_causal=True,scale=1.,enable_gqa=True)
    b=torch.nn.functional.scaled_dot_product_attention(q,k.repeat_interleave(2,1),v.repeat_interleave(2,1),is_causal=True,scale=1.)
    torch.testing.assert_close(a,b,atol=1e-12,rtol=1e-12)
    go=torch.randn_like(a)
    ga=torch.autograd.grad(a,(q,k,v),go,retain_graph=True);gb=torch.autograd.grad(b,(q,k,v),go)
    for x,y in zip(ga,gb):torch.testing.assert_close(x,y,atol=1e-12,rtol=1e-12)


def test_head_partition_preserves_forward_and_all_input_gradients(tmp_path):
    from benchmarks.training_perf.sft_large_comparison import attention as module
    binding=module.EfficientSDPA(torch,tmp_path)
    def cpu(q,k,v,attn_mask=None,dropout_p=0.,is_causal=False,scale=None,enable_gqa=False):
        logits=(q@k.transpose(-1,-2))*scale
        if attn_mask is not None:logits=logits+attn_mask
        return logits.softmax(-1)@v
    binding.original=cpu
    values=[torch.randn(1,16,17,16,dtype=torch.bfloat16,requires_grad=True) for _ in range(3)]
    a=cpu(*(x.float() for x in values),scale=1.).to(torch.bfloat16)
    b=binding.forward(*values,scale=1.)
    torch.testing.assert_close(a,b,atol=0,rtol=0)
    incoming=torch.randn_like(a)
    ga=torch.autograd.grad(a,values,incoming,retain_graph=True);gb=torch.autograd.grad(b,values,incoming)
    for x,y in zip(ga,gb):torch.testing.assert_close(x,y,atol=0,rtol=0)
