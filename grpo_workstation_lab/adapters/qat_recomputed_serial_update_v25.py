"""Unchanged parallel objective with native Marlin base and eager C norms."""

from types import FunctionType
import qat_recomputed_serial_update_v18 as _frozen18
import qat_bf16_recomputed_policy_v25 as factory

for name, value in _frozen18.__dict__.items():
    if not name.startswith('__') and name != 'factory':
        globals()[name] = value

SOURCE_RECORD = ROOT / 'grpo_workstation_lab/reports/qat_recomputed_serial_update_v25_CPU_candidate.json'
ADMISSIONS = ROOT / 'grpo_workstation_lab/orchestration/recomputed_serial_learner_admissions_v25.json'
CONTRACT = {**CONTRACT, 'kind': 'qat_recomputed_serial_update_v25',
            'actor_arithmetic_candidate': 'eager_V2_IR_vllm_c_RMSNorm_native_Marlin_base',
            'weighted_norm_arithmetic': 'installed_C_rms_norm_BF16_own_weight',
            'weighted_norm_preweight_dtype': 'previous_local_VJP_only_bfloat16',
            'unweighted_v_norm_arithmetic': 'installed_C_rms_norm_weight_None',
            'qk_arithmetic': 'installed_C_weighted_RMSNorm_then_existing_eager_BF16_RoPE',
            'decoder_arithmetic': 'installed_C_weighted_RMSNorm_then_existing_BF16_residual',
            'native_base_projection_forward': 'Marlin_uint4b8_group32_BF16_fused_QKV_gate_up',
            'native_base_projection_input_gradient': 'dense_effective_BF16_fixed_base_VJP',
            'native_base_projection_count': 410,
            'native_QKV_group_count': 60,
            'native_gate_up_group_count': 60,
            'native_marlin_use_fp32_reduce': True,
            'native_marlin_use_atomic_add': False,
            'native_gpu_cache_scope': 'one_current_layer',
            'native_cpu_cache_scope': 'one_current_layer',
            'native_cpu_cache_limit_bytes': 306561024,
            'eager_norm_forward': 'installed_torch_ops_C_rms_norm_BF16_optional_own_weight',
            'eager_norm_count': 421, 'eager_norm_token_chunk': 1024,
            'eager_norm_input_gradient': 'unchanged_previous_local_Torch_preweight_round_native_rsqrt_VJP',
            'norm_GPU_cache_release_before_cat_and_VJP': True}

for name, value in _frozen18.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _frozen18.__dict__:
        bound = FunctionType(value.__code__, globals(), value.__name__,
                             value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = bound

serialized_segment_schedule = parallel_segment_schedule


if __name__ == '__main__':
    main()
