import ast
import inspect
import linecache
from pathlib import Path
from types import ModuleType,SimpleNamespace

import small_sft62_gradient_batch as batch
import small_sft62_gradient_batch_model as model
import small_sft62_gradient_batch_bracket as bracket


def test_composition_and_observer_can_inspect_the_complete_native_main():
    source = Path(model.__file__).with_name('small_sft_forward_cache_run.py').read_text()
    changed = model.rewrite(source)
    assert 'small_sft62_gradient_batch' in changed
    compile(changed,'batch_model_recipe','exec');compile(model.source(),'batch_model','exec')
    compile(bracket.source(),'batch_model_bracket','exec')
    native_source = (Path(batch.__file__).parent/'sft.py').read_text()
    node = next(n for n in ast.parse(native_source).body if isinstance(n,ast.FunctionDef) and n.name=='main')
    function = ast.get_source_segment(native_source,node)+'\n';filename='<CPU-native-main>'
    linecache.cache[filename] = (len(function),None,function.splitlines(True),filename)
    native = ModuleType('CPU_native');exec(compile(function,filename,'exec'),vars(native))
    runner = SimpleNamespace(load=lambda *a:native)
    batch.install_runner(runner)
    actual = runner.load(Path('sft.py'),'CPU_native')
    inspected = inspect.getsource(actual.main)
    assert '_gradient_validation(' in inspected and 'optimizer.step()' in inspected
    assert 'p.grad.mul_(min(1., 1. / norm))' in inspected
