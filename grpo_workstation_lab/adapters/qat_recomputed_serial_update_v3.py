"""Unchanged BF16 numerical learner with runner-compatible checkpoint metadata."""

from types import FunctionType, SimpleNamespace

import qat_recomputed_serial_update_v1 as prior

for _name, _value in prior.__dict__.items():
    if not _name.startswith("__"):
        globals()[_name] = _value

SOURCE_RECORD = ROOT / "grpo_workstation_lab/reports/qat_recomputed_serial_update_v3_cpu_candidate.json"
ADMISSIONS = ROOT / "grpo_workstation_lab/orchestration/recomputed_serial_learner_admissions_v3.json"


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


# The current competition arm allows only a32768 combined training segment.
import qat_bf16_recomputed_policy_v2 as factory
CONTRACT = {**CONTRACT, "kind": "qat_recomputed_serial_update_v3",
            "combined_token_ceiling": 32768,
            "attention_backend": "gemma_tiled_efficient_training_v2"}
_validate_rollouts = validate_rollouts


def validate_rollouts(path, policy_version, base_sha256, maximum_segment_tokens):
    if maximum_segment_tokens != 32768:
        raise ValueError("The competition training ceiling is32768 combined tokens")
    return _validate_rollouts(path, policy_version, base_sha256, maximum_segment_tokens)


# Narrow only the original CLI choices; keep its remaining input checks.
main = FunctionType(main.__code__.replace(co_consts=tuple(
    (32768,) if value == (32768, 65536) else value for value in main.__code__.co_consts)),
    globals(), main.__name__, main.__defaults__, main.__closure__)


if __name__ == "__main__":
    main()
