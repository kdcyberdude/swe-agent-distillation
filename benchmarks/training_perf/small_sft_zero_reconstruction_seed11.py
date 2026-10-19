"""Matched seed11 for the fixed zero-replay recipe; original native seed seam."""
from pathlib import Path
from types import FunctionType

try:
    from . import small_sft_zero_reconstruction_run as recipe
except ImportError:
    import small_sft_zero_reconstruction_run as recipe


def seed11(module):
    code = module.main.__code__
    if sum(type(value) is int and value == 7 for value in code.co_consts) != 1:
        raise ValueError('Exactly one original native initialization seed required')
    constants = tuple(11 if type(value) is int and value == 7 else value for value in code.co_consts)
    changed = code.replace(co_consts=constants)
    if changed.replace(co_consts=code.co_consts) != code:
        raise ValueError('Seed source inverse failed')
    module.main = FunctionType(changed, module.__dict__, 'main_seed11')
    return module


def rewrite(source):
    source = recipe.rewrite(source)
    before = '        return module\n'
    after = "        if path.name == 'sft.py':\n            module = _seed11_native(module)\n" + before
    marker = '    edits = [\n'
    inserted = marker + '        ' + repr((before, after)) + ',\n'
    namespace = "dict(__name__='__main__', __file__=str(path), _configure_cache=configure))"
    supplied = "dict(__name__='__main__', __file__=str(path), _configure_cache=configure, _seed11_native=_seed11_native))"
    if source.count(marker) != 1 or source.count(namespace) != 1:
        raise ValueError('Exact qualified native-loader/runner required')
    changed = source.replace(marker, inserted, 1).replace(namespace, supplied, 1)
    if changed.replace(inserted, marker, 1).replace(supplied, namespace, 1) != source:
        raise ValueError('Seed runner source inverse failed')
    return changed


if __name__ == '__main__':
    path = Path(__file__).with_name('small_sft_forward_cache_run.py')
    exec(compile(rewrite(path.read_text()), __file__ + ':recipe', 'exec'),
         dict(__name__='__main__', __file__=str(path), _seed11_native=seed11))
