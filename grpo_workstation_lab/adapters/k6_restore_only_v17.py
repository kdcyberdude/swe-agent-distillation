"""Reviewed zero-step restore11 checks bound to matched-cast update17/pre-weight-BF16 norm factory."""

import argparse
from pathlib import Path
from types import FunctionType
import k6_restore_only_v11 as _frozen11

for name, value in _frozen11.__dict__.items():
    if not name.startswith('__'):
        globals()[name] = value

SOURCE_RECORD = LAB / 'reports/qat_recomputed_serial_update_v17_CPU_candidate.json'

for name, value in _frozen11.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _frozen11.__dict__:
        code = value.__code__.replace(co_names=tuple(
            'qat_recomputed_serial_update_v17' if entry == 'qat_recomputed_serial_update_v11' else entry
            for entry in value.__code__.co_names))
        bound = FunctionType(code, globals(), value.__name__, value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = bound


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    arguments = parser.parse_args()
    run(arguments.manifest)
