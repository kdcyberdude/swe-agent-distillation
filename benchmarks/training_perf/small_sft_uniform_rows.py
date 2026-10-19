"""Current selective recipe with one measured-model uniform15360 MLP partition."""
from contextlib import contextmanager
from types import FunctionType

try:
    from . import small_sft_selective_schedule as current
except ImportError:
    import small_sft_selective_schedule as current

ROWS = 15360


def build():
    parent = current.build()
    original_load = parent.load

    def selected(path,name):
        bank = original_load(path,name)
        if path.name != 'small_sft_util50_bank12_binding.py':
            return bank
        previous = bank.original_load

        def bank_load(path,name):
            core = previous(path,name)
            if path.name == 'small_sft_util50_peer_bank.py':
                original = core.PeerMLP

                class UniformRows(original):
                    def __init__(self,torch,dist,rank,rows):
                        if rows != 12288:
                            raise ValueError('Exact current R12288 constructor required')
                        super().__init__(torch,dist,rank,ROWS)
                core.PeerMLP = UniformRows
            return core
        bank.original_load = bank_load
        return bank
    parent.load = selected
    return parent


binding = contextmanager(FunctionType(current.binding.__wrapped__.__code__,
                                     {**vars(current),'build':build}))
