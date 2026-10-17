import ast
from types import SimpleNamespace

from benchmarks.training_perf import large_sft_single_bf16_global as module
from benchmarks.training_perf import large_sft_single_bf16_global_probe as probe


def test_global_product_omits_only_residual_and_local_path_is_unchanged():
    original=module.current.source();source=module.source()
    assert source.replace(module.AFTER,module.BEFORE,1)==original
    node=next(n for n in ast.walk(ast.parse(source)) if isinstance(n,ast.FunctionDef) and n.name=='product')
    calls=[]
    scope=dict(window=None,mm=lambda a,b:calls.append((a,b)) or a*b)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),'<global-product>','exec'),scope)
    assert scope['product'](2,3,5)==10 and calls==[(2,5)]
    scope['window']=1024;calls.clear()
    assert scope['product'](2,3,5)==25 and calls==[(2,5),(3,5)]


def test_oracle_reuses_original_gates_and_matched_current_control():
    source=probe.source()
    assert 'control=_current_control(torch)' in source
    assert 'operation_errors(torch' in source and 'semantic_checks(torch' in source
    provider,identity=probe.variant_sources('single_bf16_global')
    assert provider.name=='large_sft_single_bf16_global.py' and str(provider) in identity['files']


def test_actual_constructor_passes_raw_compute_core_not_the_local_vjp_wrapper(monkeypatch):
    local=SimpleNamespace(forward=lambda *_:'original-local-forward',vjp=lambda *_:'original-local-vjp')
    raw=object();seen=[]
    monkeypatch.setattr(module.native,'create',lambda *_,**kwargs:local)
    monkeypatch.setattr(module.current.packing.parent.packed,'create',lambda *_,**kwargs:raw)
    def compute(torch,core):
        assert core is raw;seen.append(core)
        return lambda *_:None,{},None
    monkeypatch.setattr(module.current,'compute',compute)
    result=module.create(object(),enabled=True)
    assert seen==[raw] and result is local
    assert result.forward(None,None,None,1024)=='original-local-forward'
    assert result.vjp(None,None,None,None,1024)=='original-local-vjp'
