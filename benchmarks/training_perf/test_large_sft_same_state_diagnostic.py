"""Same-state diagnostics cannot mutate adapters or perform an Adam step."""
import inspect
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from benchmarks.training_perf import large_sft_same_state_diagnostic as module


def test_exact_run_seams_disable_optimizer_and_preserve_cleanup():
    native = module.base.load(module.base.RESEARCH/'baseline32k-large-sft-sustained-worker-v1.py', 'same_state_cpu')
    original = inspect.getsource(native.run)
    changed = module.render_run(original)
    assert 'optimizer.step' not in changed
    assert 'parameter.grad.mul_' not in changed
    assert 'optimizer_step=0' in changed and 'optimizer_steps=0' in changed
    assert "_diagnostic.gradients(locals(), 'local')" in changed
    assert changed.index("_diagnostic.gradients(locals(), 'local')") < changed.index("stage('direct_GPU_gradient_AVG'")
    assert '_diagnostic.completed(rows[0], adapter_digest())' in changed
    assert changed.index('_diagnostic.restore') < changed.index('initial_parameters =')
    tail = original[original.index("        require(policy._group32k_operation is owned_root_method"):]
    assert changed.endswith(tail)
    module.diagnostic.private_function(changed, native.__dict__, 'run', '<same-state-CPU>')
    controller = module.render_controller(inspect.getsource(module.base.controller))
    assert 'r["optimizer_steps"] == 0' in controller
    assert 'warmup_optimizer_updates=0' in controller


def test_both_arms_share_native_forward_and_only_swap_vjp(monkeypatch):
    native_forward, native_vjp, joined_vjp = object(), object(), object()
    def native_create(torch, *, enabled):
        return SimpleNamespace(forward=native_forward, vjp=native_vjp)
    providers = iter([SimpleNamespace(create=native_create, LENGTHS=(32140,)),
                      SimpleNamespace(create=lambda torch, **kw: SimpleNamespace(vjp=joined_vjp, ledger={}))])
    monkeypatch.setattr(module.base, 'load', lambda *args: next(providers))
    core = module.provider('joined_pack256').create(None, enabled=True)
    assert core.forward is native_forward and core.vjp is joined_vjp


def test_restore_and_coordinate_capture_are_exact_and_nonmutating(tmp_path):
    names = [f'layer{i}.lora_B' for i in range(220)]
    values = {f'parameter_{i}':torch.tensor([i/256, -i/256], dtype=torch.bfloat16) for i in range(220)}
    payload, metadata = tmp_path/'state.safetensors', tmp_path/'state.json'
    save_file(values, str(payload))
    module.base.write(metadata, dict(parameter_names=names,
        tensors={key:dict(distributed=False) for key in values}))
    plan = dict(diagnostic_initial_adapter_sha256='a'*64, diagnostic_seed=7, source_sha256={'x':'b'*64},
                diagnostic_restart=dict(payload=str(payload), metadata=str(metadata)))
    capture = module.Capture(tmp_path/'output', 0, plan)
    selected = [torch.nn.Parameter(torch.zeros(2, dtype=torch.bfloat16)) for _ in names]
    namespace = dict(torch=torch, parameter_names=names, selected=selected)
    capture.restore(namespace)
    for i, parameter in enumerate(selected):
        assert torch.equal(parameter, values[f'parameter_{i}'])
        parameter.grad = torch.tensor([1/256, -1/512], dtype=torch.bfloat16)
    before = [p.grad.clone() for p in selected]
    capture.initial_verified = True
    capture.rng_before = {'CPU':'same', 'CUDA':'same'}
    capture.rng_hashes = lambda: dict(capture.rng_before)
    capture.gradients(namespace, 'local')
    capture.gradients(namespace, 'reduced')
    captured = load_file(capture.saved['local']['path'])
    assert all(torch.equal(captured[name], grad) for name, grad in zip(names, before))
    assert all(torch.equal(p.grad, grad) for p, grad in zip(selected, before))
    with pytest.raises(ValueError):
        capture.completed(dict(optimizer_step=0), 'c'*64)
    capture.completed(dict(optimizer_step=0), 'a'*64)
    with pytest.raises(ValueError):
        capture.gradients(namespace, 'local')


def test_rng_changes_fail_completed_diagnostic(tmp_path):
    plan = dict(diagnostic_initial_adapter_sha256='a'*64, diagnostic_seed=7,
                source_sha256={'x':'b'*64}, diagnostic_restart={})
    capture = module.Capture(tmp_path, 1, plan)
    capture.initial_verified = True
    capture.saved = {'local':{}}
    capture.rng_before = {'CPU':'same', 'CUDA':'old'}
    capture.rng_hashes = lambda: {'CPU':'same', 'CUDA':'changed'}
    with pytest.raises(ValueError):
        capture.completed(dict(optimizer_step=0), 'a'*64)


def test_attention_captures_only_predeclared_rank_layer_and_preserves_bytes(tmp_path):
    plan = dict(diagnostic_initial_adapter_sha256='a'*64, diagnostic_seed=7,
                source_sha256={'x':'b'*64}, diagnostic_restart={},
                diagnostic_attention_captures=module.CAPTURE_POINTS)
    capture = module.Capture(tmp_path, 3, plan)
    capture.initial_verified = True
    value = torch.arange(12).reshape(1,2,2,3).to(torch.bfloat16)
    capture.capture(9, value, value, value, value, 1024)
    assert not capture.captured
    capture.capture(10, value, value, value, value, 1024)
    assert capture.captured == {10}
    assert torch.equal(load_file(str(tmp_path/'rank3.layer10.Q.safetensors'))['Q'], value)
    manifest = module.base.read(tmp_path/'rank3.layer10.manifest.json')
    assert manifest['rank'] == 3 and manifest['initial_adapter_sha256'] == 'a'*64


def test_unknown_or_unbounded_diagnostic_fails_closed():
    with pytest.raises(ValueError):
        module.validate_plan(dict(mode='pilot', attention='native'))
    with pytest.raises(ValueError):
        module.render_run('def run():\n    pass')
