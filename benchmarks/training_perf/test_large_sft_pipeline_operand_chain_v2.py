import ast
import builtins
import copy
import inspect
from types import FunctionType,SimpleNamespace

from benchmarks.training_perf import large_sft_pipeline_operand_chain_v2 as candidate


def test_real_composed_observer_receives_shared_norm_weight_bindings_and_rank_locals():
    captured=[]
    def final(source,filename,mode):
        captured.append(source);return builtins.compile(source,filename,mode)
    compiler=FunctionType(candidate.compile_chain.__code__,{**vars(candidate),
        'builtins':SimpleNamespace(compile=final)},'compile_chain')
    compiler(inspect.getsource(candidate.parent.actual.cached.parent.local.run),'native_chain_scope','exec')
    assert len(captured)==1;source=captured[0]
    callback=next(n for n in ast.walk(ast.parse(source)) if isinstance(n,ast.Call)
        and isinstance(n.func,ast.Name) and n.func.id=='_native_chain')
    function=ast.parse('def exercise():\n    rank_local=3\n').body[0]
    function.body.append(ast.Expr(value=copy.deepcopy(callback)))
    tree=ast.fix_missing_locations(ast.Module(body=[function],type_ignores=[]))
    seen=[];norms=object();weights=object()
    scope=dict(norms=norms,weights=weights,_native_chain=seen.append)
    exec(builtins.compile(tree,'actual_generated_observer_call','exec'),scope);scope['exercise']()
    assert seen[0]['norms'] is norms and seen[0]['weights'] is weights and seen[0]['rank_local']==3
    assert "elif source is None and name.endswith('layer_scalar')" in source
    assert "root=_actual_case.load_tensor(plan,'root').cuda()" in source
    assert 'assert card==3' in source
