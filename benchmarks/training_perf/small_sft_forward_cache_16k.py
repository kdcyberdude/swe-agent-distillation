"""Fixed R16384 peer balance for the qualified actual-forward storage cache."""
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType

try:
    from . import small_sft_forward_cache as current
except ImportError:
    import small_sft_forward_cache as current

HERE = Path(__file__).resolve().parent


def bank16(path, name):
    source = path.read_text()
    before = 'return original(torch,dist,rank,12288)'
    after = 'return original(torch,dist,rank,16384)'
    if source.count(before) != 1:
        raise ValueError('Exact qualified row-transport provider required')
    changed = source.replace(before, after, 1)
    if changed.replace(after, before, 1) != source:
        raise ValueError('Peer row source inverse failed')
    module = ModuleType(name)
    module.__file__ = str(path)
    exec(compile(changed, __file__ + ':bank16', 'exec'), module.__dict__)
    return module


@contextmanager
def binding(torch, gemma, **kwargs):
    parent = current.load(HERE / 'small_sft_forward_cache.py', 'cache16_private')
    original = parent.load

    def selected(path, name):
        if path.name == 'small_sft_util50_bank12_binding.py':
            return bank16(path, name)
        return original(path, name)

    parent.load = selected
    with parent.binding(torch, gemma, **kwargs) as state:
        yield state
