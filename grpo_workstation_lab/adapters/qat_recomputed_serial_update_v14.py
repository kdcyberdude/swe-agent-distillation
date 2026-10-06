"""Frozen parallel update11 bound to factory12: QK/explicit carry, GELU off."""

from types import FunctionType
import qat_recomputed_serial_update_v11 as _frozen11
import qat_bf16_recomputed_policy_v14 as factory

for name, value in _frozen11.__dict__.items():
    if not name.startswith('__') and name != 'factory':
        globals()[name] = value

SOURCE_RECORD = ROOT / 'grpo_workstation_lab/reports/qat_recomputed_serial_update_v14_CPU_candidate.json'
ADMISSIONS = ROOT / 'grpo_workstation_lab/orchestration/recomputed_serial_learner_admissions_v14.json'
CONTRACT = {**CONTRACT, 'kind': 'qat_recomputed_serial_update_v14',
            'mlp_arithmetic': 'unchanged_factory9_eager_tanh_GELU_BF16_product',
            'qk_arithmetic': 'actor_FP32_QK_norm_RoPE_single_BF16_round',
            'decoder_arithmetic': 'actor_57_FP32_row_stat_carry_PP_resets_final59_FP32_norm',
            'initial_embedding_variance': False}

for name, value in _frozen11.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _frozen11.__dict__:
        bound = FunctionType(value.__code__, globals(), value.__name__,
                             value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = bound

serialized_segment_schedule = parallel_segment_schedule


if __name__ == '__main__':
    main()
