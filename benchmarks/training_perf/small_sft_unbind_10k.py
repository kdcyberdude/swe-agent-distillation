"""Fixed R10240 under the unchanged all-narrow cache and wide zero replay."""
from contextlib import contextmanager
from types import ModuleType

try:
    from . import small_sft_zero_reconstruction_binding as current
except ImportError:
    import small_sft_zero_reconstruction_binding as current


def build():
    parent = current.build()
    original = parent.load

    def selected(path, name):
        if path.name != 'small_sft_util50_bank12_binding.py':
            return original(path, name)
        source = path.read_text()
        before = 'return original(torch,dist,rank,12288)'
        after = 'return original(torch,dist,rank,10240)'
        if source.count(before) != 1:
            raise ValueError('Exact qualified row-transport provider required')
        changed = source.replace(before, after, 1)
        if changed.replace(after, before, 1) != source:
            raise ValueError('Peer row source inverse failed')
        module = ModuleType(name)
        module.__file__ = str(path)
        exec(compile(changed, __file__ + ':bank10', 'exec'), module.__dict__)
        return module
    parent.load = selected
    return parent


@contextmanager
def binding(torch, gemma, **kwargs):
    if kwargs.get('resident') is not True:
        raise ValueError('Explicit fixed resident-cache composition required')
    parent = build()
    with parent.binding(torch, gemma, **kwargs) as state:
        yield state
