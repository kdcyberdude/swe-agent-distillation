import ast
from pathlib import Path
from types import ModuleType

from benchmarks.training_perf import small_sft_zero_reconstruction_seed11 as candidate


def test_actual_native_seed_code_and_runner_inverse():
    here = Path(candidate.__file__).parent
    tree = ast.parse((here / 'sft.py').read_text())
    main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'main')
    module = ModuleType('native_seed_test')
    exec(compile(ast.Module(body=[main], type_ignores=[]), 'native_seed_test', 'exec'), module.__dict__)
    original = module.main.__code__
    candidate.seed11(module)
    assert original.co_consts.count(7) == 1
    assert all(not (type(value) is int and value == 7) for value in module.main.__code__.co_consts)
    assert module.main.__code__.replace(co_consts=original.co_consts) == original
    source = (here / 'small_sft_forward_cache_run.py').read_text()
    compile(candidate.rewrite(source), 'seed11_runner', 'exec')
