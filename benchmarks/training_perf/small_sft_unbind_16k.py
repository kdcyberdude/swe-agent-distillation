"""Fixed R16384 under the new all-narrow cache and wide zero-replay math."""
from contextlib import contextmanager

try:
    from . import small_sft_zero_reconstruction_binding as current
    from . import small_sft_forward_cache_16k as prior
except ImportError:
    import small_sft_zero_reconstruction_binding as current
    import small_sft_forward_cache_16k as prior


def build():
    parent = current.build()
    original = parent.load

    def selected(path, name):
        if path.name == 'small_sft_util50_bank12_binding.py':
            return prior.bank16(path, name)
        return original(path, name)
    parent.load = selected
    return parent


@contextmanager
def binding(torch, gemma, **kwargs):
    if kwargs.get('resident') is not True:
        raise ValueError('Explicit fixed resident-cache composition required')
    parent = build()
    with parent.binding(torch, gemma, **kwargs) as state:
        yield state
