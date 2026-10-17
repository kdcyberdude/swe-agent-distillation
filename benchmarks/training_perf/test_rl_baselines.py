"""CPU contract tests; no framework/model/GPU import at collection."""
import importlib.util
import os
from pathlib import Path
import signal
import subprocess
import sys

import pytest

spec = importlib.util.spec_from_file_location('rl_baseline_common', Path(__file__).parent / 'rl_baselines/common.py')
common = importlib.util.module_from_spec(spec)
spec.loader.exec_module(common)


def test_reward_uses_terminal_answer_and_keeps_zero_variance_groups():
    assert common.reward(['Answer: A', 'Answer: A'], ['A', 'A']) == [1.1, 1.1]
    assert common.reward(['Answer: A\nAnswer: B', 'no answer'], ['A', 'A']) == [.1, 0.]
    with pytest.raises(ValueError):
        common.reward(['Answer: A'], [])


def test_moe_counts_active_experts_and_router():
    config = dict(hidden_size=4, num_attention_heads=2, num_key_value_heads=1,
                  intermediate_size=6, num_hidden_layers=1, vocab_size=10,
                  model_type='gpt_oss', num_local_experts=32, num_experts_per_tok=4)
    shape = common.geometry(config)
    # Attention48 + four selected MLPs288 + router128, never all32 experts.
    assert shape['layers'][0]['linear_parameters'] == 464


def test_causal_and_sliding_pair_accounting():
    shape = dict(layers=[dict(linear_parameters=0, heads=1, dim=1, window=None)], head_parameters=0)
    assert common.forward_flops(shape, 3) == 4 * (1 + 2 + 3)
    assert common.forward_flops(shape, 2, prefix=3) == 4 * (4 + 5)
    shape['layers'][0]['window'] = 3
    assert common.forward_flops(shape, 5) == 4 * (1 + 2 + 3 + 3 + 3)
    assert common.forward_flops(shape, 2, prefix=3) == 4 * (3 + 3)


def test_lora_flops_exclude_frozen_weight_gradients_and_recompute():
    shape = dict(layers=[dict(linear_parameters=10, heads=0, dim=1, window=None)], head_parameters=5)
    # Base input VJP+forward400, head input VJP+forward40, LoRA120.
    assert common.learner_flops(shape, 8, 2, 2) == 560


def test_shared_kv_and_double_wide_mlp():
    config = dict(hidden_size=4, num_attention_heads=2, num_key_value_heads=1,
                  intermediate_size=6, num_hidden_layers=2, num_kv_shared_layers=1,
                  vocab_size=10, use_double_wide_mlp=True)
    layers = common.geometry(config)['layers']
    assert layers[0]['linear_parameters'] == 48 + 72
    assert layers[1]['linear_parameters'] == 32 + 144


def test_qat_shares_kv_only_in_global_attention():
    config = dict(hidden_size=4,num_attention_heads=2,num_key_value_heads=1,
        head_dim=2,intermediate_size=6,num_hidden_layers=2,vocab_size=10,
        layer_types=['full_attention','sliding_attention'],sliding_window=16,
        attention_k_eq_v=True)
    layers = common.geometry(config)['layers']
    assert layers[0]['linear_parameters']==32+8+72
    assert layers[1]['linear_parameters']==32+16+72


def load_baseline(name, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parent / 'rl_baselines'))
    monkeypatch.setitem(sys.modules, 'common', common)
    spec = importlib.util.spec_from_file_location('rl_baseline_'+name,
        Path(__file__).parent / 'rl_baselines' / (name+'.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_power_integral_and_phase_clipping(monkeypatch):
    reader = load_baseline('readout', monkeypatch)
    rows = [dict(monotonic_seconds=str(t), board_power_watts=str(10+2*t)) for t in range(4)]
    assert reader.integrate(rows, 'board_power_watts', .5, 2.5) == 26
    assert reader.event_work([dict(start=0, end=10, useful_flops_estimate=100)], 2, 6) == 40


def test_missing_power_coverage_is_rejected(monkeypatch):
    reader = load_baseline('readout', monkeypatch)
    rows = [dict(monotonic_seconds=str(t), board_power_watts='100') for t in [0, 1, 3]]
    with pytest.raises(ValueError, match='gap'):
        reader.integrate(rows, 'board_power_watts', 0, 3)
    with pytest.raises(ValueError, match='bracket'):
        reader.integrate(rows, 'board_power_watts', -1, 1)


def test_cycle_qualification_requires_both_edges_on_every_rank(monkeypatch):
    reader=load_baseline('readout',monkeypatch)
    ranks=[dict(steps=[dict(start=101,end=999)]) for _ in range(6)]
    assert reader.cycle_qualification(ranks,100,1000)['complete_cycle_900_qualified']
    ranks[5]['steps']=[dict(start=101,end=1001)]
    assert not reader.cycle_qualification(ranks,100,1000)['complete_cycle_900_qualified']
    ranks[5]['steps']=[dict(start=99,end=999)]
    result=reader.cycle_qualification(ranks,100,1000)
    assert not result['complete_cycle_900_qualified']
    assert result['fully_contained_optimizer_cycles_per_rank']==[1,1,1,1,1,0]


def test_cumulative_energy_covers_interior_gap_without_power_interpolation(monkeypatch):
    reader=load_baseline('readout',monkeypatch)
    rows=[dict(monotonic_seconds=str(t),energy_millijoules=str(e),board_power_watts='1')
        for t,e in [(0,1000),(1,2000),(9,12000),(10,13000)]]
    with pytest.raises(ValueError,match='gap'):
        reader.integrate(rows,'board_power_watts',.25,9.75)
    result=reader.energy_delta(rows,.25,9.75)
    assert result['energy_joules']==11.5
    assert result['energy_boundary_bracket_max_seconds']==1
    with pytest.raises(ValueError,match='boundary bracket'):
        reader.energy_delta(rows,5,9.75)
    with pytest.raises(ValueError,match='does not bracket'):
        reader.energy_delta(rows,-1,10)
    rows[-1]['energy_millijoules']='100'
    with pytest.raises(ValueError,match='reset'):
        reader.energy_delta(rows,0,10)


def test_native_owner_guard_includes_separate_rank_sessions(monkeypatch):
    controller = load_baseline('native_controller', monkeypatch)
    program = ('import subprocess,sys,time; p=subprocess.Popen([sys.executable,"-c",'
               '"import time; time.sleep(5)"],start_new_session=True); '
               'print(p.pid,flush=True); time.sleep(5)')
    parent = subprocess.Popen([sys.executable, '-c', program], stdout=subprocess.PIPE, text=True)
    child = int(parent.stdout.readline())
    try:
        assert os.getpgid(child) != os.getpgid(parent.pid)
        assert child in controller.owned_processes(parent.pid)
    finally:
        os.kill(child, signal.SIGTERM)
        parent.terminate()
        parent.wait(timeout=3)


def test_mlp_chunks_preserve_batch_major_router_order_and_native_learner(monkeypatch):
    import torch
    from types import SimpleNamespace
    mlp = load_baseline('gpt_mlp',monkeypatch)
    x = torch.arange(66,dtype=torch.float32).reshape(2,11,3)
    calls = []
    def router(value):
        return None,value[:,:2],torch.zeros(len(value),2,dtype=torch.long)
    def experts(value,indices,scores):
        calls.append(len(value))
        return value*2+scores[:,:1]
    module = SimpleNamespace(router=router,experts=experts)
    def native(value):
        flat = value.reshape(-1,3)
        _,scores,indices = router(flat)
        return experts(flat,indices,scores).reshape_as(value),scores
    with torch.no_grad():
        candidate = mlp.chunked(torch,module,native,x,chunk=4)
        reference = native(x)
    assert all(torch.equal(a,b) for a,b in zip(candidate,reference))
    assert calls[:-1]==[4,4,4,4,4,2]
    calls.clear()
    mlp.chunked(torch,module,native,x.requires_grad_(),chunk=4)
    assert calls==[22]
    assert not torch.cuda.is_initialized()


def test_inference_attention_tiles_against_native_and_fp64(monkeypatch):
    import torch
    route=load_baseline('gpt_attention',monkeypatch)
    if not Path('/alex/gemma-swe-training-perf/rl32k-20261012/runtime103-copy-v1/venv/lib/python3.12/site-packages/unsloth_zoo/temporary_patches/gpt_oss.py').exists():
        pytest.skip('Copied installed Unsloth inference source required')
    cases=route.qualify(torch,'cpu')
    assert {c['name'] for c in cases}=={'causal','sliding','cached_prefix'}
    assert all(c['passed'] and c['finite'] for c in cases)
    assert not torch.cuda.is_initialized()


def test_qat_output_buffer_keeps_values_and_native_backward(monkeypatch):
    import torch
    concat = load_baseline('qat_concat', monkeypatch)
    x = torch.arange(66,dtype=torch.float32).reshape(2,11,3)
    calls = []
    def part(value):
        return value*3
    def original(value):
        calls.append('native')
        return torch.cat([part(p) for p in value.split(4,dim=1)],dim=1)
    with torch.no_grad():
        assert torch.equal(concat.chunk_output(torch,x,original,part,1,4),original(x))
        releases=[]
        candidate=concat.chunk_output(torch,x,original,part,1,4,before_output=lambda:releases.append('released'))
        assert torch.equal(candidate,original(x))
        assert releases==['released']
    calls.clear()
    y = concat.chunk_output(torch,x.requires_grad_(),original,part,1,4,before_output=lambda:releases.append('unexpected'))
    y.sum().backward()
    assert calls==['native']
    assert torch.equal(x.grad,torch.full_like(x,3))
    assert releases==['released']
    assert not torch.cuda.is_initialized()


def test_qat_prepared_host_weights_survive_layer_transition(monkeypatch):
    from types import SimpleNamespace
    route = load_baseline('qat_host_cache', monkeypatch)
    original = lambda device, layer: None
    native = SimpleNamespace(_current_layer=original, CPU_LIMIT_BYTES=306561024,
        _CPU_CACHE={}, _GPU_CACHE={}, _METRICS=dict(native_forward_calls=0,
            GPU_layer_transitions=0, GPU_current_layer_bytes=0))
    native.clear_native_marlin_gpu_cache = lambda: native._GPU_CACHE.clear()
    restore, generation_mode = route.install(native)
    native._CPU_CACHE['prepared'] = object()
    first = native._current_layer(0, 1)
    first['bytes'] = 123
    assert native._current_layer(0, 1) is first
    second = native._current_layer(0, 2)
    assert second == dict(layer=2, items={}, bytes=0)
    assert 'prepared' in native._CPU_CACHE
    assert native._METRICS['GPU_layer_transitions'] == 1
    assert native._METRICS['GPU_current_layer_bytes'] == 0
    assert native.CPU_LIMIT_BYTES == route.PREPARED_BYTES
    generation_mode(False)
    assert not native._CPU_CACHE and not native._GPU_CACHE
    assert native._METRICS['CPU_prepared_bytes'] == 0
    assert native._current_layer is original
    assert native.CPU_LIMIT_BYTES == 306561024
    generation_mode(True)
    assert native.CPU_LIMIT_BYTES == route.PREPARED_BYTES
    assert native._current_layer is not original
    restore()
    assert native._current_layer is original
    assert native.CPU_LIMIT_BYTES == 306561024


def test_qat_inference_replica_keeps_packed_meta_and_represented_lora(monkeypatch):
    import torch
    route = load_baseline('qat_actor', monkeypatch)
    matrix = torch.arange(16, dtype=torch.bfloat16).reshape(4, 4)/16
    class Packed(torch.nn.Module):
        def __init__(self, device):
            super().__init__()
            self.weight = torch.nn.Parameter(matrix.to(device), requires_grad=False)
            self._actor_native_marlin_spec = dict(weight=matrix)
        def forward(self, x):
            return x @ self._actor_native_marlin_spec['weight'].T
    class Toy(torch.nn.Module):
        def __init__(self, device):
            super().__init__()
            self.text_model = torch.nn.Module()
            self.text_model.embed_tokens = torch.nn.Embedding(8, 4, device=device, dtype=torch.bfloat16)
            self.text_model.base = Packed(device)
            self.text_model.lora_A = torch.nn.Linear(4, 32, bias=False, device=device, dtype=torch.bfloat16)
            self.text_model.lora_B = torch.nn.Linear(32, 4, bias=False, device=device, dtype=torch.bfloat16)
            self.text_model.norm = torch.nn.RMSNorm(4, eps=1e-6, device=device, dtype=torch.bfloat16)
            self.lm_head = torch.nn.Linear(4, 8, bias=False, device=device, dtype=torch.bfloat16)
            self.lm_head.weight = self.text_model.embed_tokens.weight
        def forward(self, ids):
            x = self.text_model.embed_tokens(ids)
            return self.lm_head(self.text_model.norm(self.text_model.base(x)
                +self.text_model.lora_B(self.text_model.lora_A(x))))
    source, actor = Toy('cpu'), Toy('meta')
    audit = route.refresh(torch, source, actor, 'cpu')
    assert audit['native_packed_meta_parameters'] == 1
    assert actor.text_model.base.weight.is_meta
    assert actor.lm_head.weight is actor.text_model.embed_tokens.weight
    assert not any(p.requires_grad for p in actor.parameters())
    ids = torch.tensor([[1, 3, 5]])
    with torch.no_grad():
        assert torch.equal(source(ids), actor(ids))
        source.text_model.lora_B.weight.add_(.25)
        route.refresh(torch, source, actor, 'cpu')
        assert torch.equal(source(ids), actor(ids))
    assert source.text_model.lora_A.weight.requires_grad
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('headroom',[3*2**30,5*2**30])
def test_qat_decode_cache_pins_prefix_and_checks_checkpoint_identity(monkeypatch,headroom):
    import torch
    from types import SimpleNamespace
    route = load_baseline('qat_decode_cache', monkeypatch)
    calls, stamp, grad = [], [1], [False]
    def original(spec, device):
        calls.append(spec['path'])
        return torch.ones(2, dtype=torch.int32), torch.ones(2, dtype=torch.bfloat16)
    def require(ok, message):
        if not ok: raise ValueError(message)
    native = SimpleNamespace(_native_prepared=original, checkpoint_stat=lambda path: stamp[0], require=require)
    fake = SimpleNamespace(is_grad_enabled=lambda: grad[0],
        cuda=SimpleNamespace(mem_get_info=lambda: (headroom+16, 8*2**30)))
    audit = {}
    begin, clear, restore = route.install(fake, native, audit,headroom=headroom)
    a = dict(path='a', group_stems=('q',), group_shape=(2, 2), checkpoint_stat=1)
    b = dict(a, path='b')
    device = SimpleNamespace(type='cuda', index=0)
    native._native_prepared(a, device)
    begin()
    assert audit['qat_decode_weight_cache_budget_bytes']==16
    assert audit['qat_decode_weight_cache_headroom_bytes']==headroom
    first = native._native_prepared(a, device)
    assert native._native_prepared(a, device) is first
    native._native_prepared(b, device); native._native_prepared(b, device)
    assert calls == ['a', 'a', 'b', 'b']
    assert audit['qat_decode_weight_cache_bytes'] == 12
    assert audit['qat_decode_weight_cache_hits'] == 1
    stamp[0] = 2
    with pytest.raises(ValueError, match='checkpoint stat changed'):
        native._native_prepared(a, device)
    grad[0] = True
    native._native_prepared(a, device)
    clear()
    restore()
    assert native._native_prepared is original
    assert not torch.cuda.is_initialized()


def test_qat_prepared_snapshot_reload_checks_every_tensor_byte(monkeypatch, tmp_path):
    import torch
    from types import SimpleNamespace
    route = load_baseline('qat_host_cache', monkeypatch)
    values = {('model', ('group'+str(i),), (2, 2)):
        (torch.tensor([i, -i], dtype=torch.int32), torch.tensor([i, .5], dtype=torch.bfloat16))
        for i in range(240)}
    monkeypatch.setattr(route, 'PREPARED_BYTES', 240*12)
    native = SimpleNamespace(_CPU_CACHE=values, _METRICS={})
    path = tmp_path/'prepared.pt'
    hashes = route.snapshot(torch, native, path)
    native._CPU_CACHE = {}
    route.reload(torch, native, path, hashes)
    assert native._METRICS['CPU_prepared_bytes'] == 240*12
    assert all(torch.equal(a, b) for key in values
               for a, b in zip(values[key], native._CPU_CACHE[key], strict=True))
    native._CPU_CACHE = {}
    key = next(iter(hashes)); hashes[key][0] = 'invalid'
    with pytest.raises(ValueError, match='snapshot bytes changed'):
        route.reload(torch, native, path, hashes)
    assert not native._CPU_CACHE
    assert not torch.cuda.is_initialized()


def test_qat_learner_bias_alignment_preserves_causal_and_sliding_values(monkeypatch):
    import torch
    route = load_baseline('qat_train_attention', monkeypatch)
    for length in [13,14,15,16]:
        positions = torch.arange(length)
        for window in [None,5]:
            mask = positions[None,:] <= positions[:,None]
            if window: mask &= positions[None,:] > positions[:,None]-window
            bias = route.aligned_bias(torch,mask)
            assert bias.shape == (1,1,length,length)
            assert all(s%4==0 for s in bias.stride()[:-1])
            assert torch.equal(bias[0,0]==0,mask)
            assert torch.equal(torch.isneginf(bias[0,0]),~mask)
            hooks=route.cpu_saved_tensors(torch)
            restored=hooks.unpack_hook(hooks.pack_hook(bias))
            assert restored.stride()==bias.stride() and torch.equal(restored,bias)
            broadcast=bias.expand(1,4,length,length)
            restored=hooks.unpack_hook(hooks.pack_hook(broadcast))
            assert restored.stride()==broadcast.stride() and torch.equal(restored,broadcast)
            values=[torch.randn(1,2,length,8,dtype=torch.float64).requires_grad_() for _ in range(3)]
            incoming=torch.randn_like(values[0])
            expected=torch.nn.functional.scaled_dot_product_attention(*values,attn_mask=mask)
            actual=torch.nn.functional.scaled_dot_product_attention(*values,attn_mask=bias.double())
            assert torch.equal(actual,expected)
            a=torch.autograd.grad(actual,values,incoming,retain_graph=True)
            b=torch.autograd.grad(expected,values,incoming)
            assert all(torch.equal(x,y) for x,y in zip(a,b,strict=True))
    assert not torch.cuda.is_initialized()


def test_qat_fused_decode_reuse_is_exact_and_scoped_to_each_call(monkeypatch):
    import torch
    from types import SimpleNamespace
    route=load_baseline('qat_projection_reuse',monkeypatch)
    weight=torch.arange(24,dtype=torch.bfloat16).reshape(6,4)
    calls=[]
    def original(x,spec):
        calls.append(spec['output_slice'])
        a,b=spec['output_slice']
        return (x@weight.T)[...,a:b].contiguous()
    native=SimpleNamespace(_native_forward=original,checkpoint_stat=lambda _:7,
        require=lambda ok,message:None if ok else (_ for _ in ()).throw(ValueError(message)))
    def forward(x,mutate=False):
        values=[]
        for a,b in [(0,2),(2,4),(4,6)]:
            spec=dict(path='checkpoint',checkpoint_stat=7,group_stems=('q','k','v'),
                group_shape=(6,4),output_slice=(a,b))
            values.append(native._native_forward(x,spec))
            if mutate: x.add_(1)
        return values
    actor=SimpleNamespace(text_model=SimpleNamespace(forward=forward))
    audit={};restore=route.install(torch,native,actor,audit)
    x=torch.arange(4,dtype=torch.bfloat16).reshape(1,1,4)
    with torch.no_grad():
        expected=forward(x);calls.clear()
        a=actor.text_model.forward(x)
        b=actor.text_model.forward(x)
        assert all(torch.equal(p,q) for p,q in zip(a,expected,strict=True))
        assert all(torch.equal(p,q) for p,q in zip(b,expected,strict=True))
        assert len(calls)==2 and audit['qat_decode_fused_projection_hits']==4
        calls.clear();a=actor.text_model.forward(x.clone(),mutate=True)
        b=forward(x.clone(),mutate=True)
        assert all(torch.equal(p,q) for p,q in zip(a,b,strict=True))
        assert len(calls)==6
        calls.clear();actor.text_model.forward(x.expand(1,2,4));assert len(calls)==3
    restore()
    assert native._native_forward is original and actor.text_model.forward is forward
    assert not torch.cuda.is_initialized()


def test_qat_streamed_backward_head_chunks_preserve_mask_and_all_vjps(monkeypatch):
    import torch
    from types import SimpleNamespace
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2]/'grpo_workstation_lab/adapters'))
    import gemma_tiled_efficient_training_v4 as kernel
    import gemma_tiled_efficient_training_v8 as backend
    route=load_baseline('qat_train_attention',monkeypatch)
    gpu_kv=load_baseline('qat_gpu_kv',monkeypatch)
    monkeypatch.setattr(backend,'QUERY_CHUNK',4)
    original_backward=backend._ReleasedInputsBackward
    candidate_backward=gpu_kv.create(backend,lambda:None)
    import inspect
    assert inspect.unwrap(candidate_backward.backward).__globals__['QUERY_HEAD_CHUNK']==2
    def math(q,k,v,qs,ks,window,scale):
        qp=torch.arange(qs,qs+q.shape[2])[:,None];kp=torch.arange(ks,ks+k.shape[2])[None,:]
        mask=kp<=qp
        if window:mask &= kp>qp-window
        return torch.nn.functional.scaled_dot_product_attention(q.float(),
            k.float().repeat_interleave(q.shape[1]//k.shape[1],1),
            v.float().repeat_interleave(q.shape[1]//v.shape[1],1),attn_mask=mask,scale=scale).to(q.dtype)
    monkeypatch.setattr(kernel,'_attend',math)
    for heads,window in [(4,None),(16,5)]:
        values=[torch.randn(1,h,13,8,dtype=torch.bfloat16)*.2 for h in [32,heads,heads]]
        incoming=torch.randn(1,13,32,8,dtype=torch.bfloat16)
        operands=[v.double().requires_grad_() for v in values]
        mask=torch.arange(13)[None,:]<=torch.arange(13)[:,None]
        if window:mask &= torch.arange(13)[None,:]>torch.arange(13)[:,None]-window
        ref=torch.nn.functional.scaled_dot_product_attention(operands[0],
            operands[1].repeat_interleave(32//heads,1),operands[2].repeat_interleave(32//heads,1),
            attn_mask=mask,scale=1.).transpose(1,2)
        gradients=torch.autograd.grad(ref,operands,incoming.double())
        for chunk in [4,2]:
            monkeypatch.setattr(backend,'BACKWARD_QUERY_HEAD_CHUNK',chunk)
            monkeypatch.setattr(backend,'_ReleasedInputsBackward',candidate_backward if chunk==2 else original_backward)
            operands=[v.detach().requires_grad_() for v in values]
            with route.cpu_saved_tensors(torch):
                out,_=backend.tiled_attention_forward(SimpleNamespace(is_causal=True,
                    sliding_window=window,num_key_value_groups=32//heads),*operands,
                    backend.TrainingMask(13,window),scaling=1.,is_causal=True)
                actual=torch.autograd.grad(out,operands,incoming)
            for a,b in zip([out,*actual],[ref,*gradients],strict=True):
                assert torch.isfinite(a).all()
                assert float(((a.double()-b).norm()/b.norm()).detach()) <= .02
    assert not torch.cuda.is_initialized()


def test_qat_async_staging_is_bounded_and_restores_cpu_cache_on_failure(monkeypatch):
    from types import SimpleNamespace
    route=load_baseline('qat_async_weights',monkeypatch)
    calls=[];events=[]
    class Value:
        def __init__(self,value):self.value=value
        def pin_memory(self):return Value(self.value)
        def to(self,device,non_blocking=False):
            calls.append(non_blocking);return self.value
        def numel(self):return 1
        def element_size(self):return 4
    class Event:
        def __init__(self):self.done=False;events.append(self)
        def record(self):pass
        def synchronize(self):self.done=True
    torch=SimpleNamespace(cuda=SimpleNamespace(Event=Event),is_grad_enabled=lambda:False)
    specs=[dict(path='checkpoint',layer=i,group_stems=(str(i),),group_shape=(1,1)) for i in range(6)]
    def key(s):return s['path'],s['group_stems'],s['group_shape']
    values={key(s):(Value(s['layer']),Value(s['layer']+10)) for s in specs}
    native=SimpleNamespace(_CPU_CACHE=values.copy(),_GPU_CACHE={})
    def prepared(s,device):return tuple(v.to(device) for v in native._CPU_CACHE[key(s)])
    native._native_prepared=prepared
    def forward(input_ids,fail=False):
        result=[]
        for s in specs:
            result.append(native._native_prepared(s,SimpleNamespace(index=0)))
            assert sum(not e.done for e in events)<=2
            if fail and s['layer']==3:raise RuntimeError('injected copy failure')
        return result
    actor=SimpleNamespace(text_model=SimpleNamespace(forward=forward));audit={}
    restore=route.install(torch,native,actor,audit)
    assert actor.text_model.forward(input_ids=SimpleNamespace(shape=(1,1)))==[(i,i+10) for i in range(6)]
    assert all(calls) and all(e.done for e in events) and native._CPU_CACHE==values
    calls.clear();actor.text_model.forward(input_ids=SimpleNamespace(shape=(1,128)))
    assert not any(calls)
    with pytest.raises(RuntimeError,match='injected'):
        actor.text_model.forward(input_ids=SimpleNamespace(shape=(1,1)),fail=True)
    assert all(e.done for e in events) and native._CPU_CACHE==values
    restore()
    assert native._native_prepared is prepared and actor.text_model.forward is forward


def test_qat_mirrored_optimizer_preserves_native_states_and_clipping(monkeypatch):
    import torch
    # Optimizer's capture-health check queries CUDA even for CPU parameters.
    monkeypatch.setattr(torch.cuda,'is_available',lambda:False)
    monkeypatch.setattr(torch.accelerator,'current_accelerator',lambda **kwargs:None)
    route=load_baseline('qat_cpu_shards',monkeypatch)
    assert all(r['passed'] for r in route.qualify(torch,'cpu'))
    assert not torch.cuda.is_initialized()


def test_cpu_masks_match_native_causal_sliding_and_cached_padding(monkeypatch):
    import torch
    masks=load_baseline('gpt_masks',monkeypatch)
    assert all(c['passed'] for c in masks.qualify(torch,'cpu'))
    assert not torch.cuda.is_initialized()


def test_query_buffers_reuse_retired_inputs_without_changing_learner(monkeypatch):
    import torch
    concat=load_baseline('qat_concat',monkeypatch)
    rotary=load_baseline('qat_rotary',monkeypatch)
    x=torch.randn(1,2050,32,8,dtype=torch.bfloat16)
    def norm_part(value):return value*2
    def norm_original(value):return torch.cat([norm_part(p) for p in value.split(1024,1)],1)
    def part(value,c,s,unsqueeze_dim=2):return value*c.unsqueeze(2)+value.flip(-1)*s.unsqueeze(2)
    c,s=torch.randn(1,2050,8,dtype=x.dtype),torch.randn(1,2050,8,dtype=x.dtype)
    def original(value,c,s,unsqueeze_dim=2):
        return torch.cat([part(p,cc,ss) for p,cc,ss in zip(value.split(1024,1),c.split(1024,1),s.split(1024,1))],1)
    with torch.no_grad():
        retired=x.clone();expected=norm_original(x)
        candidate=concat.chunk_output(torch,retired,norm_original,norm_part,1,reuse_input=True)
        assert candidate is retired and torch.equal(candidate,expected)
        expected=original(x,c,s);retired=x.clone()
        candidate=rotary.buffer(torch,retired,c,s,part,original,reuse_input=True)
        assert candidate is retired and torch.equal(candidate,expected)
    a,b=x.clone().requires_grad_(),x.clone().requires_grad_()
    incoming=torch.randn_like(x)
    candidate=rotary.buffer(torch,a,c,s,part,original,reuse_input=True)
    assert candidate is not a
    assert torch.equal(torch.autograd.grad(candidate,a,incoming)[0],torch.autograd.grad(original(b,c,s),b,incoming)[0])
    assert not torch.cuda.is_initialized()


def test_frozen_expert_bias_preserves_forward_and_input_vjp(monkeypatch):
    import torch
    bias_module = load_baseline('gpt_bias',monkeypatch)
    apply = bias_module.operator(torch)
    generator = torch.Generator().manual_seed(7)
    value = torch.randn(1050,16,generator=generator,dtype=torch.bfloat16)
    bias = torch.randn(32,16,generator=generator,dtype=torch.bfloat16)
    indices = torch.arange(1050)%32
    incoming = torch.randn(value.shape,generator=generator,dtype=value.dtype)
    x = value.clone().requires_grad_()
    native = x+bias[indices]
    candidate = apply(x.clone(),bias,indices)
    assert torch.equal(native,candidate)
    assert torch.equal(torch.autograd.grad(candidate,x,incoming)[0],incoming)
    with pytest.raises(ValueError,match='frozen'):
        apply(value.clone(),bias.requires_grad_(),indices)
    assert not torch.cuda.is_initialized()


def test_sliding_cache_compaction_keeps_full_attention_and_native_tail(monkeypatch):
    import torch
    from transformers.cache_utils import DynamicSlidingWindowLayer
    cache = load_baseline('qat_cache',monkeypatch)
    native = DynamicSlidingWindowLayer(16)
    candidate = DynamicSlidingWindowLayer(16)
    audit = {}
    with torch.no_grad():
        for length in [128,1,4]:
            k = torch.arange(4*length*8,dtype=torch.bfloat16).reshape(1,4,length,8)
            v = k*2
            expected = native.update(k,v)
            full = candidate.update(k,v)
            old = full[0].untyped_storage().data_ptr()
            cache.compact(torch,candidate,audit)
            assert full[0].untyped_storage().data_ptr()==old
            assert all(torch.equal(a,b) for a,b in zip(full,expected))
            assert torch.equal(candidate.keys,native.keys)
            assert torch.equal(candidate.values,native.values)
            assert candidate.keys.untyped_storage().nbytes()<=2*candidate.keys.numel()*candidate.keys.element_size()
    assert audit['qat_cache_tails_compacted']==2
    assert audit['qat_cache_unused_storage_bytes_released']>0
    assert not torch.cuda.is_initialized()


def test_expert_staging_selects_two_biases_and_two_lora_additions(monkeypatch):
    import ast
    bias = load_baseline('gpt_bias',monkeypatch)
    source = '''def forward(self):
    mm1_out = mm1_out + lora_delta * scaling
    if self.gate_up_proj_bias is not None:
        sorted_expert_ids = flat_top_k[sorted_indices]
        bias_expanded = self.gate_up_proj_bias[sorted_expert_ids]
        mm1_out = mm1_out + bias_expanded
    mm2_out = mm2_out + lora_delta * scaling
    if self.down_proj_bias is not None:
        bias_expanded = self.down_proj_bias[sorted_expert_ids]
        mm2_out = mm2_out + bias_expanded
'''
    code = ast.unparse(bias.stage_gate_bias(source))
    assert code.count('bounded_bias(')==2
    assert code.count('bounded_scaled_add(')==2


def test_bias_staging_preserves_nonzero_lora_gradient_chain(monkeypatch):
    import torch
    bias_module = load_baseline('gpt_bias',monkeypatch)
    apply = bias_module.operator(torch)
    scaled = bias_module.scaled_operator(torch)
    generator = torch.Generator().manual_seed(19)
    def sample(*shape):
        return torch.randn(shape,generator=generator,dtype=torch.bfloat16)*.1
    x, w1, w2, bias, incoming = sample(1050,16),sample(16,64),sample(32,16),sample(4,64),sample(1050,16)
    a,b = sample(16,4).float(),sample(4,64).float()
    indices = torch.arange(len(x))%4
    def evaluate(staged):
        xx,aa,bb = [p.clone().requires_grad_() for p in (x,a,b)]
        projected = xx@w1
        delta = (xx@aa.bfloat16())@bb.bfloat16()
        projected = scaled(projected,delta,2.) if staged else projected+delta*2.
        projected = apply(projected,bias,indices) if staged else projected+bias[indices]
        gate,up = projected[:,::2].clamp(max=7),projected[:,1::2].clamp(-7,7)
        result = ((up+1)*gate*torch.sigmoid(gate*1.702))@w2
        return result,torch.autograd.grad(result,(xx,aa,bb),incoming)
    native, native_grad = evaluate(False)
    candidate, candidate_grad = evaluate(True)
    assert torch.equal(native,candidate)
    assert all(torch.equal(a,b) for a,b in zip(native_grad,candidate_grad))
    assert all(bool(torch.count_nonzero(g)) for g in candidate_grad)
    assert not torch.cuda.is_initialized()


def test_frozen_k_route_qualifies_full_prefill_and_preserves_learner(monkeypatch,tmp_path):
    import torch
    route = load_baseline('qat_k_proj',monkeypatch)
    policy = torch.nn.Module();policy.layers=torch.nn.ModuleList()
    for _ in range(60):
        layer=torch.nn.Module();layer.self_attn=torch.nn.Module()
        projection=torch.nn.Linear(4,4,bias=False,dtype=torch.bfloat16)
        projection.weight.requires_grad_(False)
        projection._actor_native_marlin_spec={'shape':[4,4]}
        layer.self_attn.k_proj=projection;policy.layers.append(layer)
    projection=policy.layers[0].self_attn.k_proj
    original=projection.forward; audit={}
    restore=route.install(torch,policy,audit,tmp_path)
    x=torch.randn(1,1050,4,dtype=torch.bfloat16)
    try:
        with torch.no_grad():
            candidate=projection(x);native=original(x)
            assert torch.equal(candidate,native)
        assert all(g['passed'] and g['actual_prefill_tokens']==1050 for g in audit['qat_frozen_k_projection_gates'].values())
        xx=x.clone().requires_grad_();yy=x.clone().requires_grad_()
        assert torch.equal(torch.autograd.grad(projection(xx).sum(),xx)[0],torch.autograd.grad(original(yy).sum(),yy)[0])
    finally:
        restore()
    assert projection.forward==original
    assert not torch.cuda.is_initialized()


def test_checkpointed_experts_keep_full_router_and_all_vjps(monkeypatch):
    import torch
    train=load_baseline('gpt_train',monkeypatch)
    class Experts(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.a=torch.nn.Parameter(torch.randn(4,8,4,dtype=torch.float64)*.1)
            self.b=torch.nn.Parameter(torch.randn(4,4,8,dtype=torch.float64)*.1)
        def forward(self,x,indices,scores):
            result=torch.zeros_like(x)
            for e in range(4):
                token,slot=torch.where(indices==e)
                if len(token):result=result.index_add(0,token,((x[token]@self.a[e])@self.b[e])*scores[token,slot,None])
            return result
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__();self.weight=torch.nn.Parameter(torch.randn(8,4,dtype=torch.float64)*.1)
            self.experts=Experts();self.router_calls=[]
        def router(self,x):
            self.router_calls.append(len(x));logits=x@self.weight;top,indices=logits.topk(2,dim=-1)
            return logits,top.softmax(-1),indices
        def forward(self,x):
            flat=x.reshape(-1,8);_,scores,indices=self.router(flat)
            return self.experts(flat,indices,scores).reshape_as(x),scores
    model=Model();x=torch.randn(2,11,8,dtype=torch.float64).requires_grad_();incoming=torch.randn_like(x)
    native=model(x);native_grad=torch.autograd.grad(native[0],[x,*model.parameters()],incoming)
    candidate=train.chunked(torch,model,x,chunk=4)
    candidate_grad=torch.autograd.grad(candidate[0],[x,*model.parameters()],incoming)
    assert model.router_calls==[22,22]
    assert all(torch.allclose(a,b,rtol=1e-12,atol=1e-12) for a,b in zip(native,candidate))
    assert all(torch.allclose(a,b,rtol=1e-12,atol=1e-12) for a,b in zip(native_grad,candidate_grad))
    assert not torch.cuda.is_initialized()


def test_output_projection_chunks_preserve_forward_and_parameter_vjps(monkeypatch):
    import torch
    projection=load_baseline('gpt_projection',monkeypatch)
    a=torch.randn(8,4,dtype=torch.float64).requires_grad_()
    b=torch.randn(4,6,dtype=torch.float64).requires_grad_()
    w=torch.randn(8,6,dtype=torch.float64)
    x=torch.randn(1,2050,8,dtype=torch.float64).requires_grad_()
    incoming=torch.randn(1,2050,6,dtype=torch.float64)
    def original(value):return value@w+((value@a)@b)*2
    native=original(x);ng=torch.autograd.grad(native,[x,a,b],incoming)
    candidate=projection.chunked(torch,original,x);cg=torch.autograd.grad(candidate,[x,a,b],incoming)
    assert torch.allclose(native,candidate,rtol=1e-12,atol=1e-12)
    assert all(torch.allclose(n,c,rtol=1e-12,atol=1e-12) for n,c in zip(ng,cg))
    with torch.no_grad():assert torch.equal(projection.chunked(torch,original,x),original(x))
    assert not torch.cuda.is_initialized()


def test_rotary_geometry_reads_actual_layers_and_ignores_global_kv(monkeypatch):
    import torch
    from types import SimpleNamespace,MethodType
    rotary=load_baseline('qat_rotary',monkeypatch)
    def part(x,c,s,unsqueeze_dim=2):return x*2
    def original(x,c,s,unsqueeze_dim=2):return torch.cat([part(p,c,s) for p in x.split(1024,1)],1)
    monkeypatch.setitem(sys.modules,'qat_chunked_activations_policy_v1',
        SimpleNamespace(chunked_rotary=original,apply_rotary_pos_emb=part))
    namespace={'apply_rotary_pos_emb':original}
    exec('def forward(self,x,c,s): return apply_rotary_pos_emb(x,c,s,unsqueeze_dim=2)',namespace)
    class ForbiddenGlobalKV:
        def __getattribute__(self,name):raise RuntimeError('Per-layer attributes must not be read globally')
    layers=[]
    for kv in [4,16]:
        module=SimpleNamespace(head_dim=8,q_proj=SimpleNamespace(base_layer=SimpleNamespace(weight=SimpleNamespace(shape=(256,4)))),
            k_proj=SimpleNamespace(weight=SimpleNamespace(shape=(kv*8,4))))
        module.forward=MethodType(namespace['forward'],module)
        layers.append(SimpleNamespace(self_attn=module))
    policy=SimpleNamespace(config=ForbiddenGlobalKV(),text_model=SimpleNamespace(layers=layers))
    restore=rotary.install(torch,policy,{})
    try:
        x=torch.randn(1,2050,32,8,dtype=torch.bfloat16);c=s=torch.ones(1,2050,8,dtype=x.dtype)
        with torch.no_grad():assert torch.equal(layers[0].self_attn.forward(x.clone(),c,s),original(x,c,s))
    finally:restore()
    assert not torch.cuda.is_initialized()


def test_model_offload_hooks_end_before_grpo_loss_transform(monkeypatch):
    import torch
    train=load_baseline('gpt_train',monkeypatch)
    model=torch.nn.Linear(8,4,dtype=torch.float64)
    x=torch.randn(3,8,dtype=torch.float64).requires_grad_()
    incoming=torch.randn(3,4,dtype=torch.float64)
    native=model(x)
    native_grad=torch.autograd.grad(native,[x,*model.parameters()],incoming)
    with torch.autograd.graph.save_on_cpu():
        with pytest.raises(RuntimeError,match='saved tensor hooks'):
            torch.func.grad(lambda y:y.square().sum())(native)
    original=model.forward;audit={}
    restore=train.install_offload(torch,model,audit)
    try:
        from functools import wraps
        from types import MethodType
        # Reproduce the installed Accelerate unwrap loop without importing a
        # GPU training dependency into this CPU-only regression suite.
        original_for_unwrap=model.forward
        @wraps(original_for_unwrap)
        def mixed_precision_wrapper(*args,**kwargs):
            return original_for_unwrap(*args,**kwargs)
        forward=mixed_precision_wrapper
        while hasattr(forward,'__wrapped__'):
            forward=forward.__wrapped__
            if forward==original_for_unwrap:
                break
        model.forward=MethodType(forward,model)
        candidate=model(x)
        transformed=torch.func.grad(lambda y:y.square().sum())(candidate)
        assert torch.equal(transformed,2*candidate)
        candidate_grad=torch.autograd.grad(candidate,[x,*model.parameters()],incoming)
        assert torch.equal(native,candidate)
        # Packed transposed operands can select a different CPU BLAS layout;
        # compare double VJPs at machine-roundoff scale, not bitwise identity.
        assert all(torch.allclose(a,b,rtol=1e-14,atol=1e-14) for a,b in zip(native_grad,candidate_grad))
    finally:
        restore()
    assert model.forward==original
    assert not torch.cuda.is_initialized()


def test_local_attention_tiles_preserve_masks_cache_positions_and_all_vjps(monkeypatch):
    import torch
    local=load_baseline('e2b_local_attention',monkeypatch)
    for n,m in [(23,23),(5,17)]:
        offset=m-n;window=9
        qpos=torch.arange(offset,offset+n)[:,None];kpos=torch.arange(m)[None,:]
        causal=(kpos<=qpos)&(kpos>qpos-window)
        mask=causal[None,None].expand(2,1,n,m).clone()
        mask[0,...,:2]=False;mask[1,...,-3:]=False
        for supplied in [mask,torch.zeros_like(mask,dtype=torch.float64).masked_fill(~mask,float('-inf'))]:
            tensors=[torch.randn(2,h,s,8,dtype=torch.float64).requires_grad_()
                     for h,s in [(4,n),(1,m),(1,m)]]
            q,k,v=tensors;incoming=torch.randn_like(q)
            native=torch.nn.functional.scaled_dot_product_attention(q,k.repeat_interleave(4,1),
                v.repeat_interleave(4,1),attn_mask=supplied,dropout_p=0.,scale=1.)
            ng=torch.autograd.grad(native,tensors,incoming)
            candidate=local.attention(torch,q,k,v,supplied,1.,chunk=4,window=window)
            cg=torch.autograd.grad(candidate,tensors,incoming)
            assert torch.allclose(native,candidate,rtol=1e-12,atol=1e-12)
            assert all(torch.allclose(a,b,rtol=1e-12,atol=1e-12) for a,b in zip(ng,cg))
    assert not torch.cuda.is_initialized()


def test_inner_checkpoint_preserves_nonreentrant_policy_after_trainer_patch(monkeypatch):
    import torch
    from torch.utils import checkpoint as module
    train=load_baseline('gpt_train',monkeypatch)
    original=module.checkpoint
    monkeypatch.setattr(module,'_unsloth_pristine_checkpoint',original,raising=False)
    def forced_smart_policy(*args,**kwargs):
        raise AssertionError('Inner chunks must not call the forced smart-offload shim')
    monkeypatch.setattr(module,'checkpoint',forced_smart_policy)
    x=torch.randn(5,8,dtype=torch.float64).requires_grad_()
    w=torch.randn(8,3,dtype=torch.float64).requires_grad_()
    native=(x@w).square();incoming=torch.randn_like(native)
    ng=torch.autograd.grad(native,[x,w],incoming)
    candidate=train.native_checkpoint(lambda t:(t@w).square(),x)
    cg=torch.autograd.grad(candidate,[x,w],incoming)
    assert torch.equal(native,candidate)
    assert all(torch.equal(a,b) for a,b in zip(ng,cg))
    assert not torch.cuda.is_initialized()


def test_batched_generation_excludes_padding_after_each_native_eos(monkeypatch):
    import torch
    generation=load_baseline('generation',monkeypatch)
    tokens=torch.tensor([[4,5,6,7,8,2,0,0],[4,5,6,7,9,10,11,3]])
    assert generation.lengths(torch,tokens,4,[2,3])==[2,4]
    assert generation.lengths(torch,tokens,4,2)==[2,4]
    assert generation.lengths(torch,tokens,4,None)==[4,4]
    assert not torch.cuda.is_initialized()


def test_private_counter_lifetime_brackets_roi_without_waiting_for_training_tail(monkeypatch):
    from types import SimpleNamespace
    sampler=load_baseline('byte_sampler_v3',monkeypatch)
    calls=[]
    class Loader:
        def exec_module(self,module):
            class Counters:
                def start(self,seconds=1280):calls.append(seconds)
            module.Counters=Counters
            module.start_counter_host=lambda *args:module.Counters()
    loader=Loader()
    monkeypatch.setattr(sampler.importlib.util,'spec_from_file_location',lambda *args:SimpleNamespace(loader=loader))
    monkeypatch.setattr(sampler.importlib.util,'module_from_spec',lambda *args:SimpleNamespace())
    host=sampler.start_counter_host(None,None,None,{}, {})
    host.start();host.start(seconds=970)
    assert calls==[960,970]


def test_rotary_output_buffer_matches_native_chunks_and_input_gradient(monkeypatch):
    import torch
    rotary=load_baseline('qat_rotary',monkeypatch)
    def part(x,c,s,unsqueeze_dim=2):
        rotated=torch.cat([-x[...,4:],x[...,:4]],dim=-1)
        return x*c.unsqueeze(unsqueeze_dim)+rotated*s.unsqueeze(unsqueeze_dim)
    def original(x,c,s,unsqueeze_dim=2):
        return torch.cat([part(a,b,d,unsqueeze_dim) for a,b,d in zip(x.split(1024,1),c.split(1024,1),s.split(1024,1))],1)
    x=torch.randn(1,2049,2,8,dtype=torch.bfloat16)
    c,s=torch.randn(1,2049,8,dtype=x.dtype),torch.randn(1,2049,8,dtype=x.dtype)
    with torch.no_grad():assert torch.equal(rotary.buffer(torch,x,c,s,part,original),original(x,c,s))
    xx=x.clone().requires_grad_();yy=x.clone().requires_grad_()
    assert torch.equal(torch.autograd.grad(rotary.buffer(torch,xx,c,s,part,original).sum(),xx)[0],torch.autograd.grad(original(yy,c,s).sum(),yy)[0])
    assert not torch.cuda.is_initialized()
