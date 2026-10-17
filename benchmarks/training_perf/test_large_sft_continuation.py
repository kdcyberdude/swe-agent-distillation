import inspect

import pytest
import torch
from safetensors.torch import load_file, save_file

from benchmarks.training_perf import large_sft_continuation as module
from benchmarks.training_perf.training_state import export_training_state


def test_continuation_preserves_real_clip_adam_and_cleanup():
    native = module.base.load(module.base.RESEARCH/'baseline32k-large-sft-sustained-worker-v1.py', 'continuation_cpu')
    original = inspect.getsource(native.run)
    rendered = module.render_run(original)
    assert 'for repetition in range(1):' in rendered
    assert rendered.index('_continuation.restore') < rendered.index('initial_digest =')
    assert rendered.index('_continuation.completed') < rendered.index('_evaluate_quality')
    begin, end = '                began_sync = time.monotonic()', '                began_wait = time.monotonic()'
    assert rendered[rendered.index(begin):rendered.index(end)] == original[original.index(begin):original.index(end)].replace("int(optimizer.state[p]['step'])==max(1,repetition)", "int(optimizer.state[p]['step'])==4")
    tail = original[original.index("        require(policy._group32k_operation is owned_root_method"):]
    assert rendered.endswith(tail)
    assert "warmup=False,optimizer_step=4" in rendered
    module.diagnostic.private_function(rendered, native.__dict__, 'run', '<CPU-continuation>')
    controller = module.render_controller(inspect.getsource(module.base.controller))
    assert 'r["optimizer_steps"] == 4' in controller
    with pytest.raises(ValueError): module.render_run('def run(): pass')


def test_restored_adam_matches_uninterrupted_fourth_update(tmp_path):
    names = [f'layer{i}.lora_A' for i in range(220)]
    parameters = [torch.nn.Parameter(torch.tensor([0.25, -0.5], dtype=torch.bfloat16)) for _ in names]
    optimizer = torch.optim.AdamW(parameters, lr=1e-5)
    for step in range(3):
        for p in parameters: p.grad = torch.tensor([0.012*(step+1), -0.023], dtype=torch.bfloat16)
        optimizer.step()
    export_training_state(parameters, names, optimizer, tmp_path, 0)
    restart = dict(metadata=str(tmp_path/'rank0.training-state.json'), payload=str(tmp_path/'rank0.training-state.safetensors'))
    plan = dict(diagnostic_initial_adapter_sha256='a'*64, diagnostic_seed=7, source_sha256={'x':'b'*64},
        diagnostic_restart=restart, diagnostic_attention_captures=[])
    loaded = [torch.nn.Parameter(torch.zeros_like(p)) for p in parameters]
    restored_optimizer = torch.optim.AdamW(loaded, lr=1e-5)
    continuation = module.Continuation(tmp_path/'receipts', 0, plan)
    namespace = dict(torch=torch, parameter_names=names, selected=loaded, optimizer=restored_optimizer)
    continuation.restore(namespace)
    for old,new in zip(parameters,loaded):
        assert torch.equal(old,new)
        assert all(torch.equal(optimizer.state[old][key], restored_optimizer.state[new][key]) for key in ('step','exp_avg','exp_avg_sq'))
        old.grad = new.grad = torch.tensor([-0.031, 0.17], dtype=torch.bfloat16)
    optimizer.step(); restored_optimizer.step()
    for old,new in zip(parameters,loaded):
        assert torch.equal(old,new) and int(restored_optimizer.state[new]['step']) == 4
        assert all(torch.equal(optimizer.state[old][key], restored_optimizer.state[new][key]) for key in ('step','exp_avg','exp_avg_sq'))
    with pytest.raises(ValueError): continuation.restore(namespace)
    tensors = load_file(restart['payload']); tensors['optimizer_0_step'] = torch.tensor(2.)
    save_file(tensors,restart['payload'])
    namespace['optimizer'] = torch.optim.AdamW(loaded,lr=1e-5)
    with pytest.raises(ValueError): continuation.restore(namespace)


def test_rng_or_incomplete_adam_continuation_fails_closed(tmp_path):
    plan = dict(diagnostic_initial_adapter_sha256='a'*64, diagnostic_seed=7,
        source_sha256={'x':'b'*64}, diagnostic_restart={}, diagnostic_attention_captures=[])
    continuation = module.Continuation(tmp_path,0,plan)
    continuation.initial_verified = True
    continuation.rng_before = {'CPU':'same','CUDA':'same'}
    continuation.rng_hashes = lambda: {'CPU':'changed','CUDA':'same'}
    p = torch.nn.Parameter(torch.tensor(1.))
    optimizer = torch.optim.AdamW([p]); optimizer.state[p] = dict(step=torch.tensor(4.))
    with pytest.raises(ValueError):
        continuation.completed(dict(rows=[dict(warmup=False,optimizer_step=4)], selected=[p]*220,
                                    optimizer=optimizer, final_digest='b'*64))


@pytest.mark.parametrize('attempt',['abcd','f'*32+'-native','ffffffff-ffff-ffff-ffff-ffffffffffff',None])
def test_invalid_or_noncanonical_attempt_uuid_fails_before_framework_startup(attempt):
    plan = dict(mode='continuation',attention='native',updates=1,minimum_seconds=0,
        diagnostic_seed=7,diagnostic_attention_captures=[],diagnostic_restart=dict(completed_native_updates=3),
        cost=dict(worker_seconds=450,controller_seconds=480,allocator_bytes={str(i):22*2**30 for i in range(6)}),
        quality_fixture={'present':True},root_admission=dict(admitted=True,attempt_id=attempt))
    with pytest.raises(ValueError,match='UUID'):
        module.validate_plan(plan)
