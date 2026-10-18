"""Current recipe with 16384-row source MLP chunks and unchanged peer partition."""
from contextlib import contextmanager
import inspect
import linecache
from types import FunctionType

try:
    from . import small_sft_selective_schedule as current
except ImportError:
    import small_sft_selective_schedule as current

BEFORE = '        return (8192 if module.gate_proj.weight.shape[0]==12288 else 2048) if sm89 else 16384'
AFTER = '        return 16384'


def rewrite(source):
    if source.count(BEFORE) != 1:
        raise ValueError('Exact selected source/receiver MLP chunk policy required')
    changed = source.replace(BEFORE,AFTER,1)
    if changed.replace(AFTER,BEFORE,1) != source:
        raise ValueError('Source chunk policy inverse failed')
    return changed


def build():
    parent = current.build()
    original_load = parent.load

    def selected(path,name):
        bank = original_load(path,name)
        if path.name == 'small_sft_util50_bank12_binding.py':
            original = bank.binding.__wrapped__
            source = rewrite(inspect.getsource(original))
            filename = __file__+':private_bank'
            linecache.cache[filename] = (len(source),None,source.splitlines(True),filename)
            scope = dict(original.__globals__)
            exec(compile(source,filename,'exec'),scope)
            bank.binding = scope['binding']
        return bank
    parent.load = selected
    return parent


binding = contextmanager(FunctionType(current.binding.__wrapped__.__code__,
                                     {**vars(current),'build':build}))
