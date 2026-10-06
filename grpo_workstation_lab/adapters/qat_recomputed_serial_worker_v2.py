"""The same instrumented BF16 learner with the corrected raw-input controls."""

from types import FunctionType

import qat_recomputed_serial_execution_v2 as control
import qat_recomputed_serial_worker_v1 as prior
import recomputed_serial_execution_v2 as parent

for _name, _value in prior.__dict__.items():
    if not _name.startswith("__") and _name not in {"control", "parent"}:
        globals()[_name] = _value
for _name, _value in prior.__dict__.items():
    if (_name != "measured_calls" and isinstance(_value, FunctionType)
            and _value.__module__ == prior.__name__):
        _bound = FunctionType(_value.__code__, globals(), _value.__name__,
                              _value.__defaults__, _value.__closure__)
        _bound.__kwdefaults__ = _value.__kwdefaults__
        globals()[_name] = _bound

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    execute(parser.parse_args().manifest.resolve())
