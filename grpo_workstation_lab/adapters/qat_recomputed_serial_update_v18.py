"""Unchanged parallel update17 with actor93 unweighted V RMS rsqrt."""

from types import FunctionType
import qat_recomputed_serial_update_v17 as _frozen17
import qat_bf16_recomputed_policy_v18 as factory

for name, value in _frozen17.__dict__.items():
    if not name.startswith('__') and name != 'factory':
        globals()[name] = value

SOURCE_RECORD = ROOT / 'grpo_workstation_lab/reports/qat_recomputed_serial_update_v18_CPU_candidate.json'
ADMISSIONS = ROOT / 'grpo_workstation_lab/orchestration/recomputed_serial_learner_admissions_v18.json'
CONTRACT = {**CONTRACT, 'kind': 'qat_recomputed_serial_update_v18',
            'weighted_norm_arithmetic': 'actor93_FP32_rsqrt_BF16_preweight_BF16_weight_product',
            'weighted_norm_preweight_dtype': 'bfloat16',
            'weighted_norm_count': 361,
            'unweighted_v_norm_arithmetic': 'actor93_FP32_rsqrt_final_BF16',
            'unweighted_v_norm_count': 60,
            'qk_arithmetic': 'actor93_weighted_RMSNorm_cast_eager_BF16_RoPE',
            'decoder_arithmetic': 'actor93_weighted_RMSNorm_cast_eager_BF16_residual'}

for name, value in _frozen17.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _frozen17.__dict__:
        bound = FunctionType(value.__code__, globals(), value.__name__,
                             value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = bound

serialized_segment_schedule = parallel_segment_schedule


if __name__ == '__main__':
    main()
