"""BF16 rank32 learner with the vLLM final-softcap dtype order."""

from types import FunctionType
import qat_recomputed_serial_update_v3 as _previous
import qat_bf16_softcap_binding_v1 as _softcap

for _name, _value in _previous.__dict__.items():
    if not _name.startswith("__"):
        globals()[_name] = _value
for _name, _value in _previous.__dict__.items():
    if isinstance(_value, FunctionType) and _value.__globals__ is _previous.__dict__:
        _bound = FunctionType(_value.__code__, globals(), _value.__name__,
                              _value.__defaults__, _value.__closure__)
        _bound.__kwdefaults__ = _value.__kwdefaults__
        globals()[_name] = _bound

SOURCE_RECORD = ROOT / "grpo_workstation_lab/reports/qat_recomputed_serial_update_v4_cpu_candidate.json"
ADMISSIONS = ROOT / "grpo_workstation_lab/orchestration/recomputed_serial_learner_admissions_v4.json"
CONTRACT = {**CONTRACT, "kind": "qat_recomputed_serial_update_v4",
            "score_arithmetic": "head_dtype_softcap_then_float32_log_softmax"}
_update = update


def update(*args, **kwargs):
    with _softcap.bind(old.resum):
        return _update(*args, **kwargs)


if __name__ == "__main__":
    main()
