"""Current compressed selective cache,14336 frozen MLP peer rows per pair."""
from contextlib import contextmanager
import inspect
from types import FunctionType

import small_sft_compressed_mlp_scratch_cache as current


def provider(bank):
    source = inspect.getsource(bank.selected)
    before,after = 'return original(torch,dist,rank,12288)', 'return original(torch,dist,rank,14336)'
    if source.count(before) != 1: raise ValueError('Exact selected R12288 provider required')
    changed = source.replace(before,after,1)
    if changed.replace(after,before,1) != source: raise ValueError('Peer quota inverse failed')
    exec(compile(changed,__file__+':provider','exec'),vars(bank))
    bank.base.load = bank.selected
    return bank


def build():
    parent = current.build()
    native = parent.load
    def load(path,name):
        module = native(path,name)
        return provider(module) if path.name == 'small_sft_util50_bank12_binding.py' else module
    parent.load = load
    return parent


binding = contextmanager(FunctionType(current.binding.__wrapped__.__code__,
    {**current.binding.__wrapped__.__globals__,'build':build}))
