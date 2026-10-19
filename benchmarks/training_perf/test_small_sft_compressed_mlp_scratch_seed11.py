"""Keep the original seed seam separate from the private scratch recipe."""
from pathlib import Path
from types import ModuleType
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import small_sft_compressed_mlp_scratch_seed11 as worker


def test_seed11_uses_private_recipe_without_mutating_original():
    source = (HERE/'small_sft_forward_cache_run.py').read_text()
    changed = worker.rewrite(source)
    assert "'../small_sft_compressed_mlp_scratch_cache.py'" in changed
    assert "'../small_sft_compressed_mlp_scratch_binding.py'" in changed
    assert '_seed11_native=_seed11_native' in changed and 'extension_path=_compressed_extension' in changed
    assert 'with unbind.binding' in changed
    assert worker.rewrite.__globals__['recipe'] is worker.recipe
    assert worker.parent.rewrite.__globals__['recipe'] is not worker.recipe
    assert worker.parent.seed11 is worker.rewrite.__globals__['seed11']
    compile(changed,'compressed_MLP_seed11_recipe','exec')


def test_original_seed_change_preserves_native_code():
    module = ModuleType('seed_contract')
    exec('def main():\n    return 7\n',module.__dict__)
    original = module.main
    assert worker.parent.seed11(module) is module
    assert module.main()==11 and original()==7
    assert module.main.__code__.co_code==original.__code__.co_code
