"""Standalone single-worker dQ-only cuBLASLt preference experiment."""
import hashlib
import inspect
import textwrap

import small_sft_gradient_layout as parent


def dq_bmm(torch,left,right):
    # The standalone probe has no concurrent BLAS callers. This process-global
    # preference is not admitted for the multithreaded training worker.
    original = torch.backends.cuda.preferred_blas_library()
    try:
        torch.backends.cuda.preferred_blas_library('cublaslt')
        return torch.bmm(left,right)
    finally:
        torch.backends.cuda.preferred_blas_library(original)


def build(torch, *, arena=None):
    owned = parent.build(torch,column_output=False,arena=arena)
    original = owned.vjp
    before = 'torch.bmm(ds,k[:,:end])'
    after = '_dq_bmm(torch,ds,k[:,:end])'
    assert owned.source.count(before)==1
    changed = owned.source.replace(before,after,1)
    assert changed.replace(after,before,1)==owned.source
    scope = dict(original.__globals__,**inspect.getclosurevars(original).nonlocals,
        _dq_bmm=dq_bmm)
    exec(compile(textwrap.dedent(changed),__file__+':dQ-only','exec'),scope)
    assert owned.backward.__globals__['_vjp'] is original
    owned.backward.__globals__['_vjp'] = scope['vjp']
    owned.vjp = scope['vjp']
    owned.source = changed
    owned.proof.update(DQ_backend='scoped_cublaslt_preference_single_worker_only',
        VJP_source_sha256=hashlib.sha256(changed.encode()).hexdigest())
    return owned
