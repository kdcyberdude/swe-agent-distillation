"""Frozen parallel update11 bound to factory12: QK/decoder fusion, GELU off."""

from types import FunctionType
import qat_recomputed_serial_update_v11 as _frozen11
import qat_bf16_recomputed_policy_v12 as factory

for name, value in _frozen11.__dict__.items():
    if not name.startswith('__') and name != 'factory':
        globals()[name] = value

SOURCE_RECORD = ROOT / 'grpo_workstation_lab/reports/qat_recomputed_serial_update_v12_CPU_candidate.json'
ADMISSIONS = ROOT / 'grpo_workstation_lab/orchestration/recomputed_serial_learner_admissions_v12.json'
CONTRACT = {**CONTRACT, 'kind': 'qat_recomputed_serial_update_v12',
            'mlp_arithmetic': 'unchanged_factory9_eager_tanh_GELU_BF16_product',
            'qk_arithmetic': 'actor_FP32_QK_norm_RoPE_single_BF16_round',
            'decoder_arithmetic': 'actor_FP32_fused_pre_post_FF_norm_residual_single_BF16_round'}

for name, value in _frozen11.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _frozen11.__dict__:
        bound = FunctionType(value.__code__, globals(), value.__name__,
                             value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = bound

serialized_segment_schedule = parallel_segment_schedule


if __name__ == '__main__':
    main()
