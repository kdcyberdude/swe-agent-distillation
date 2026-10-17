import ast

from benchmarks.training_perf import large_sft_host_prefetch_probe as m


def test_real_canonical_bootstrap_keeps_full_controls_and_checks_mixed_layers():
    source=m.source();ast.parse(source)
    assert 'for index in (4,5,6)' in source and 'assert len(selected)==10' in source
    assert 'GPU_MLP=(6,),verify_native_base=True' in source
    assert "(True,'full_attention')" in source and "(False,'sliding_attention')" in source
    assert 'expected_gx,*expected_gp=torch.autograd.grad' in source
    assert source.count('finite=bool(torch.isfinite(')==3 and source.count('_save_difference(')==3
    assert 'candidate_LoRA_gradients' in source and 'signal.alarm(240)' in source
    assert m._run.__globals__['stage'].run is m.probe_run
    assert m._stage.candidate.Stage is m.candidate.Stage


def test_checkpoint_scalar_rewrite_still_applies_to_the_actual_compiled_probe():
    seen=[]
    def capture(source,filename,mode,*args,**kwargs):seen.append(source);return compile(source,filename,mode,*args,**kwargs)
    from types import FunctionType,SimpleNamespace
    rewrite=m.canonical.canonical.probe_compile
    patched=FunctionType(rewrite.__code__,{**rewrite.__globals__,'builtins':SimpleNamespace(compile=capture)},'compile')
    patched(m.source(),'probe.py','exec')
    assert len(seen)==1 and "elif name.endswith('layer_scalar')" not in seen[0]
    assert "elif source is None and name.endswith('layer_scalar')" in seen[0]
    assert '_verify_checkpoint_scalars' in seen[0]
