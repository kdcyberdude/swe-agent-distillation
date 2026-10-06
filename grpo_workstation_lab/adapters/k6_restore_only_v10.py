"""Unchanged zero-step K6 restore checks bound to serialupdate10/factory10."""

import argparse
from pathlib import Path
from types import FunctionType
import k6_restore_only_v1 as previous

for name, value in previous.__dict__.items():
    if not name.startswith('__'):
        globals()[name] = value

SOURCE_RECORD = LAB / 'reports/qat_recomputed_serial_update_v10_CPU_candidate.json'

for name, value in previous.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is previous.__dict__:
        code = value.__code__.replace(co_names=tuple(
            'qat_recomputed_serial_update_v10' if entry == 'qat_recomputed_serial_update_v9' else entry
            for entry in value.__code__.co_names))
        bound = FunctionType(code, globals(), value.__name__, value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = bound


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    arguments = parser.parse_args()
    run(arguments.manifest)
