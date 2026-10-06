"""Unchanged BF16 numerical learner with runner-compatible checkpoint metadata."""

from types import FunctionType, SimpleNamespace

import qat_recomputed_serial_update_v1 as prior

for _name, _value in prior.__dict__.items():
    if not _name.startswith("__"):
        globals()[_name] = _value

SOURCE_RECORD = ROOT / "grpo_workstation_lab/reports/qat_recomputed_serial_update_v2_cpu_candidate.json"
ADMISSIONS = ROOT / "grpo_workstation_lab/orchestration/recomputed_serial_learner_admissions_v2.json"


def export_json(value, *args, **kwargs):
    # This exact state object is emitted inside the unchanged update bytecode,
    # before its stage is atomically published. Other JSON output is untouched.
    if isinstance(value, dict) and {"rank_state_sha256", "applied_prepared_sha256"} <= value.keys():
        value = {**value, "rank": CONTRACT["rank"], "alpha": CONTRACT["alpha"], "base_model": BASE.name}
    return prior.json.dumps(value, *args, **kwargs)


# A local serializer facade avoids modifying the shared json module or any
# frozen function. Only update output gains the three required identity fields.
json = SimpleNamespace(loads=prior.json.loads, dumps=export_json)
for _name, _value in prior.__dict__.items():
    if isinstance(_value, FunctionType) and _value.__module__ == prior.__name__:
        _bound = FunctionType(_value.__code__, globals(), _value.__name__, _value.__defaults__, _value.__closure__)
        _bound.__kwdefaults__ = _value.__kwdefaults__
        globals()[_name] = _bound


if __name__ == "__main__":
    main()
