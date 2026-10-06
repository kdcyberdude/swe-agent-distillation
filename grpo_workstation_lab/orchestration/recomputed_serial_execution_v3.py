"""Existing parent controller bound to runner-compatible learner/provenance."""

from pathlib import Path
import sys
from types import FunctionType

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "grpo_workstation_lab/adapters"))
import qat_recomputed_serial_execution_v3 as contract
import recomputed_serial_execution_v1 as prior

for _name, _value in prior.__dict__.items():
    if not _name.startswith("__") and _name != "contract":
        globals()[_name] = _value
ADMISSIONS = LAB / "orchestration/recomputed_serial_learner_admissions_v2.json"
for _name, _value in prior.__dict__.items():
    if isinstance(_value, FunctionType) and _value.__module__ == prior.__name__:
        _bound = FunctionType(_value.__code__, globals(), _value.__name__, _value.__defaults__, _value.__closure__)
        _bound.__kwdefaults__ = _value.__kwdefaults__
        globals()[_name] = _bound


if __name__ == "__main__":
    sys.exit(main())
