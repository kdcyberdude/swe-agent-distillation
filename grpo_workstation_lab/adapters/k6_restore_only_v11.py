"""Frozen zero-step restore checks bound to update11 with FP32 BF16 reductions."""

import argparse
from pathlib import Path
from types import FunctionType
import k6_restore_only_v10 as _frozen10
from qat_bf16_reduction_scope_v1 import full_precision_bf16_reduction

for name, value in _frozen10.__dict__.items():
    if not name.startswith('__'):
        globals()[name] = value

SOURCE_RECORD = LAB / 'reports/qat_recomputed_serial_update_v11_CPU_candidate.json'

for name, value in _frozen10.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _frozen10.__dict__:
        code = value.__code__.replace(co_names=tuple(
            'qat_recomputed_serial_update_v11' if entry == 'qat_recomputed_serial_update_v10' else entry
            for entry in value.__code__.co_names))
        bound = FunctionType(code, globals(), value.__name__, value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = bound

_bound_run = run


def run(*args, **kwargs):
    with full_precision_bf16_reduction():
        return _bound_run(*args, **kwargs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    arguments = parser.parse_args()
    run(arguments.manifest)
