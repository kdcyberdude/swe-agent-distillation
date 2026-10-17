"""Reuse the native gate/up sibling output inside each original MLP tile.

The retained helper keeps the exact native GEMM, represented outputs and
independent input VJPs. It removes the second execution of the same grouped
gate/up forward and retains at most one 44 MiB detached sibling.
"""
from contextlib import contextmanager
import importlib.util
from pathlib import Path


@contextmanager
def binding(policy, native, *, enabled=False):
    if enabled is not True:
        raise ValueError('Explicit native MLP sibling reuse required')
    path = Path(__file__).parent / 'research/sft31-current-grouped-training-binding-resume-20261009-helper-v1.py'
    spec = importlib.util.spec_from_file_location('large_sft_native_MLP_reuse', path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    with helper.training_binding(native, enabled=True) as (stats, install):
        install(policy)
        yield stats


def install_scope(torch, policy, native):
    """Context injected only into a new, source-pinned worker."""
    return binding(policy, native, enabled=True)
