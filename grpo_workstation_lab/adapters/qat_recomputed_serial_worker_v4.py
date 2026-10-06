"""Instrument the compatible learner with the existing original-unit controls."""

import argparse
from contextlib import contextmanager
from types import FunctionType

import qat_recomputed_serial_execution_v4 as control
import qat_recomputed_serial_update_v2 as learner
import qat_recomputed_serial_worker_v1 as prior
import recomputed_serial_execution_v4 as parent

for _name, _value in prior.__dict__.items():
    if not _name.startswith("__") and _name not in {"control", "learner", "parent", "measured_calls"}:
        globals()[_name] = _value
for _name, _value in prior.__dict__.items():
    if isinstance(_value, FunctionType) and _value.__module__ == prior.__name__:
        _bound = FunctionType(_value.__code__, globals(), _value.__name__, _value.__defaults__, _value.__closure__)
        _bound.__kwdefaults__ = _value.__kwdefaults__
        globals()[_name] = _bound

# Rebind the actual generator, then decorate it. Cloning contextlib's wrapper
# would lose its own globals and would still capture the old learner.
measured_calls = contextmanager(FunctionType(prior.measured_calls.__wrapped__.__code__, globals(),
    prior.measured_calls.__wrapped__.__name__, prior.measured_calls.__wrapped__.__defaults__))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    execute(parser.parse_args().manifest.resolve())
