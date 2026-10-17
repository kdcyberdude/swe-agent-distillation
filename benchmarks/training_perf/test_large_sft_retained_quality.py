import hashlib
import inspect
import sys

import pytest
import torch
from benchmarks.training_perf import large_sft_retained_quality as module
from benchmarks.training_perf.training_state import export_training_state


def test_eval_renderer_keeps_native_setup_scorer_and_drain_without_training():
    native = module.base.load(module.base.RESEARCH/'baseline32k-large-sft-sustained-worker-v1.py', 'retained_eval_CPU')
    original = inspect.getsource(native.run)
    source = module.render_run(original)
    assert source[source.index('        native.disable_native_marlin_cpu_mirror()'):source.index('        selected =')] == original[original.index('        native.disable_native_marlin_cpu_mirror()'):original.index('        selected =')]
    assert all(text not in source for text in ('optimizer.step','loss.backward','for repetition','export_training_state(selected','attention_binding(torch'))
    assert source.index('restored_digest = _restore') < source.index('initial_digest =') < source.index('_evaluate_quality')
    assert "runtime.weights.cursor.index == 15" in source
    assert "stage('final_native_drain', runtime.drain.drain_FSDP)" in source
    module.diagnostic.private_function(source,vars(native),'run','<CPU-eval>')
    scored = module.render_quality(inspect.getsource(module.quality.evaluate))
    assert 'runtime.weights = original_weights' not in scored
    # The entire native forward, selected log-probability arithmetic, record
    # assignment, aggregation and preserved-state scope must remain identical.
    begin,end = '        with namespace["unused_kv"].binding','        completed = True'
    actual = scored[scored.index(begin):scored.index(end)]
    expected = inspect.getsource(module.quality.evaluate)
    assert actual == expected[expected.index(begin):expected.index(end)]
    module.diagnostic.private_function(scored,vars(module.quality),'evaluate','<CPU-quality>')
    controller = module.render_controller(inspect.getsource(module.base.controller))
    assert 'and not released' in controller and 'r["optimizer_steps"] == 0' in controller
    with pytest.raises(ValueError): module.render_run('def run(): pass')


def test_restore_checks_actual_adapter_bytes_and_rejects_stale_identity(tmp_path):
    names = [f'layer{i}.lora_A' for i in range(220)]
    original = [torch.nn.Parameter(torch.tensor([i/256,-.5],dtype=torch.bfloat16)) for i in range(220)]
    optimizer = torch.optim.AdamW(original,lr=1e-5)
    for parameter in original: parameter.grad = torch.ones_like(parameter)
    optimizer.step()
    export_training_state(original,names,optimizer,tmp_path,0)
    digest = hashlib.sha256()
    for parameter in original: digest.update(parameter.detach().view(torch.uint8).numpy().tobytes())
    record = dict(metadata=dict(path=str(tmp_path/'rank0.training-state.json')),
        payload=dict(path=str(tmp_path/'rank0.training-state.safetensors')),adapter_sha256=digest.hexdigest())
    loaded = [torch.nn.Parameter(torch.zeros_like(p)) for p in original]
    fresh = torch.optim.AdamW(loaded,lr=1e-5)
    namespace = dict(torch=torch,plan=dict(retained_state=record),selected=loaded,parameter_names=names,optimizer=fresh)
    assert module.restore(namespace) == digest.hexdigest()
    assert all(torch.equal(a,b) for a,b in zip(original,loaded)) and not fresh.state
    record['adapter_sha256'] = '0'*64
    with pytest.raises(ValueError,match='bytes'): module.restore(namespace)
    record['adapter_sha256'] = digest.hexdigest()
    namespace['parameter_names'] = names[::-1]
    with pytest.raises(ValueError,match='names'): module.restore(namespace)
    namespace['parameter_names'] = names
    loaded[0].grad = torch.zeros_like(loaded[0])
    with pytest.raises(ValueError,match='empty gradients'): module.restore(namespace)


def test_eval_rejects_training_modes_and_updates_before_checkpoint_access():
    plan = dict(mode='pilot',attention='common_native',updates=1)
    with pytest.raises(ValueError,match='zero updates'): module.validate_plan(plan)


def test_entrypoint_preserves_source_pinned_plan_path_through_artifact_symlink(tmp_path,monkeypatch):
    disk = tmp_path/'disk'; disk.mkdir()
    alias = tmp_path/'repository_results'; alias.symlink_to(disk,target_is_directory=True)
    plan = alias/'evaluation.plan.json'; plan.write_text('{}')
    calls = []
    monkeypatch.setattr(sys,'argv',['retained_quality','--plan',str(plan),'--output',str(tmp_path/'output')])
    monkeypatch.setattr(module.diagnostic,'private_function',lambda *_: lambda *args:calls.append(args))
    module.main()
    assert calls[0][0] == plan.absolute() and calls[0][0] != plan.resolve()
