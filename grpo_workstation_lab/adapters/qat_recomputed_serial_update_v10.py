"""Frozen serial9 K6 learner bound only to the actor-aligned GELU factory10."""

from types import FunctionType
import qat_recomputed_serial_update_v9 as previous
import qat_bf16_recomputed_policy_v10 as factory

for name, value in previous.__dict__.items():
    if not name.startswith('__') and name != 'factory':
        globals()[name] = value

SOURCE_RECORD = ROOT / 'grpo_workstation_lab/reports/qat_recomputed_serial_update_v10_CPU_candidate.json'
ADMISSIONS = ROOT / 'grpo_workstation_lab/orchestration/recomputed_serial_learner_admissions_v10.json'
CONTRACT = {**CONTRACT, 'kind': 'qat_recomputed_serial_update_v10',
            'mlp_arithmetic': 'actor_FP32_tanh_GELU_up_product_single_BF16_round'}

for name, value in previous.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is previous.__dict__:
        bound = FunctionType(value.__code__, globals(), value.__name__,
                             value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = bound


if __name__ == '__main__':
    main()
