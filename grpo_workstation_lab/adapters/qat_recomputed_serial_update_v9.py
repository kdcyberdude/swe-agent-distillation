"""BF16 K=6 update/export/resume bound to attention8 return-transfer repair."""

from types import FunctionType
import qat_recomputed_serial_update_v3 as _previous
import qat_bf16_recomputed_policy_v9 as factory
import qat_bf16_softcap_binding_v1 as softcap

for name, value in _previous.__dict__.items():
    if not name.startswith("__") and name != "factory":
        globals()[name] = value

SOURCE_RECORD = ROOT / "grpo_workstation_lab/reports/qat_recomputed_serial_update_v9_cpu_candidate.json"
ADMISSIONS = ROOT / "grpo_workstation_lab/orchestration/recomputed_serial_learner_admissions_v9.json"
CONTRACT = {**CONTRACT, "kind": "qat_recomputed_serial_update_v9",
            "attention_backend": "gemma_tiled_efficient_training_v8",
            "score_arithmetic": "head_dtype_softcap_then_float32_log_softmax"}

for name, value in _previous.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _previous.__dict__:
        bound = FunctionType(value.__code__, globals(), value.__name__,
                             value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = bound

_update = update


def update(*args, **kwargs):
    with softcap.bind(old.resum):
        return _update(*args, **kwargs)


if __name__ == "__main__":
    main()
