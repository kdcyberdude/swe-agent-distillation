"""CPU proof of isolated diagnostic seams and byte-preserving capture helpers."""
import ast
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from benchmarks.training_perf import large_sft_gradient_diagnostic as diagnostic

SOURCE=Path(__file__).parent/'research/baseline32k-large-sft-sustained-worker-v1.py'


def function_source(name):
    text=SOURCE.read_text()
    node=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name==name)
    return ast.get_source_segment(text,node)


def test_warmup_only_keeps_original_cleanup_and_no_quality_exports():
    original=function_source('run');changed=diagnostic.render_warmup_run(original)
    assert 'for repetition in range(1)' in changed
    assert '_diagnostic.initial(locals())' in changed
    assert 'measured_updates=0' in changed
    assert 'export_training_state(selected' not in changed
    tail=original[original.index("        require(policy._group32k_operation is owned_root_method"):]
    assert changed.endswith(tail)
    assert "loss = stage('real_native_SFT_loss'" in changed
    assert "stage('real_native_SFT_backward'" in changed


def test_binding_captures_actual_layer_before_unchanged_vjp():
    original=function_source('attention_binding');changed=diagnostic.render_binding(original)
    assert '_diagnostic.capture(ctx.layer_idx, q, k, v, incoming, ctx.window)' in changed
    assert changed.index('_diagnostic.capture')<changed.index('gradients = core.vjp')
    assert 'ctx.layer_idx = layer_idx' in changed
    assert 'module.layer_idx' in changed
    assert 'return (*gradients, None, None)' in changed


def test_bad_seam_fails_closed():
    with pytest.raises(ValueError):diagnostic.render_warmup_run('def run():\n    pass')
    with pytest.raises(ValueError):diagnostic.render_binding('def binding():\n    pass')


@pytest.mark.parametrize('admission', [{}, {'attempt_id': ''}])
def test_missing_cohort_identity_rejected_before_runtime(admission):
    plan = dict(mode='warmup_diagnostic', attention='dual_flash', root_admission=admission)
    with pytest.raises(ValueError, match='Exact bounded warmup'):
        diagnostic.validate_plan(plan)


def test_capture_rank_layer_budget_and_same_represented_bytes(tmp_path):
    from safetensors.torch import load_file
    capture=diagnostic.Capture(tmp_path,2,'0'*64,{'source':'1'*64},maximum_bytes=1024)
    x=torch.arange(12).reshape(1,2,2,3).to(torch.bfloat16)
    go=x.transpose(1,2)
    with pytest.raises(ValueError):capture.capture(59,x,x,x,go,None)
    capture.initial_verified=True
    capture.capture(59,x,x,x,go,None)
    assert capture.captured=={59}
    torch.testing.assert_close(load_file(str(tmp_path/'rank2.layer59.Q.safetensors'))['Q'],x,rtol=0,atol=0)
    capture.capture(59,x,x,x,go,None)
    capture.capture(2,x,x,x,go,1024)
    assert capture.captured=={59}
    with pytest.raises(MemoryError):
        capture.maximum_bytes=1;capture.capture(5,x,x,x,go,None)


def test_completed_requires_real_warmup_and_all_boundaries(tmp_path):
    capture=diagnostic.Capture(tmp_path,2,'0'*64,{'source':'1'*64})
    capture.initial_verified=True
    with pytest.raises(ValueError):capture.completed({'warmup':True},'0'*64)
    capture.captured=set(diagnostic.LAYERS)
    capture.completed({'warmup':True},'0'*64)
    assert (tmp_path/'rank2.diagnostic-summary.json').exists()


def test_raw_summary_changes_only_warmup_guard():
    import inspect
    import sys
    sys.path.insert(0,str(Path(__file__).parent))
    import large_sft_run as base
    original=inspect.getsource(base.capture_local_gradients)
    changed=diagnostic.render_local_gradients(original)
    assert changed==original.replace(' or namespace["repetition"] == 0','',1)
    ast.parse(changed)


def test_private_binding_and_run_functions_compile_without_execution():
    import sys
    sys.path.insert(0,str(Path(__file__).parent))
    import large_sft_run as base
    native=base.load(SOURCE,'diagnostic_cpu_original_native')
    import inspect
    binding=diagnostic.private_function(diagnostic.render_binding(inspect.getsource(native.attention_binding)),
        {**native.__dict__,'_diagnostic':None},'attention_binding','<CPU-binding>')
    run=diagnostic.private_function(diagnostic.render_warmup_run(inspect.getsource(native.run)),
        {**native.__dict__,'_diagnostic':None},'run','<CPU-run>')
    assert callable(binding) and callable(run)


def test_diagnostic_controller_needs_no_measured_release():
    import inspect
    import sys
    sys.path.insert(0,str(Path(__file__).parent))
    import large_sft_run as base
    source=diagnostic.render_controller(inspect.getsource(base.controller))
    assert 'assert trainer.returncode == 0 and released' not in source
    assert 'assert trainer.returncode == 0,' in source
    assert 'released = True' not in source.replace('                released = True','')
    assert 'measured_updates=0' in source and 'warmup_optimizer_updates=1' in source
    assert 'r["diagnostic_complete"]' in source
    assert callable(diagnostic.private_function(source,base.__dict__,'controller','<CPU-controller>'))
