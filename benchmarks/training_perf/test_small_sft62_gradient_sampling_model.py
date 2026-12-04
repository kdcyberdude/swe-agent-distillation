import ast
import inspect
import linecache
from pathlib import Path
from types import ModuleType,SimpleNamespace

import small_sft62_gradient_batch as native
import small_sft62_gradient_sampling as graph
import small_sft62_gradient_sampling_model as model
import small_sft62_gradient_sampling_bracket as bracket


def test_full_native_main_uses_owned_graph_validator_and_preserves_outer_optimizer():
    here=Path(model.__file__).parent;recipe=model.rewrite((here/'small_sft_forward_cache_run.py').read_text())
    assert 'small_sft62_gradient_sampling as gradient_batch' in recipe
    compile(recipe,'graph_model_recipe','exec');compile(bracket.source(),'graph_model_bracket','exec')
    source=(here/'sft.py').read_text()
    node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='main')
    function=ast.get_source_segment(source,node)+'\n';filename='<graph-CPU-native-main>'
    linecache.cache[filename]=(len(function),None,function.splitlines(True),filename)
    module=ModuleType('graph_CPU_native');exec(compile(function,filename,'exec'),vars(module))
    runner=SimpleNamespace(load=lambda *a:module);graph.install_runner(runner)
    loaded=runner.load(Path('sft.py'),'graph_CPU_native')
    assert type(loaded.main.__globals__['_gradient_validation']) is graph.Validation
    inspected=inspect.getsource(loaded.main)
    assert 'optimizer.step()' in inspected and 'p.grad.mul_(min(1., 1. / norm))' in inspected
    assert native.BLOCK not in inspected and '_gradient_validation(' in inspected
