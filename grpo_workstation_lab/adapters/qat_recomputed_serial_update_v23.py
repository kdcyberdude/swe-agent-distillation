"""Unchanged parallel update18 with source-bound native Marlin base forwards."""

from types import FunctionType
import qat_recomputed_serial_update_v18 as _frozen18
import qat_bf16_recomputed_policy_v23 as factory

for name, value in _frozen18.__dict__.items():
    if not name.startswith('__') and name != 'factory':
        globals()[name] = value

SOURCE_RECORD = ROOT / 'grpo_workstation_lab/reports/qat_recomputed_serial_update_v23_CPU_candidate.json'
ADMISSIONS = ROOT / 'grpo_workstation_lab/orchestration/recomputed_serial_learner_admissions_v23.json'
CONTRACT = {**CONTRACT, 'kind': 'qat_recomputed_serial_update_v23',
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
            'literal_norm_forward': 'actor93_Triton_bound5376_R1024_warps8_and_QKV_endpoints',
            'literal_norm_count': 421,
            'literal_norm_token_chunk': 1024,
            'literal_norm_input_gradient': 'unchanged_previous_local_Torch_preweight_round_native_rsqrt_VJP'}

for name, value in _frozen18.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _frozen18.__dict__:
        bound = FunctionType(value.__code__, globals(), value.__name__,
                             value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = bound

serialized_segment_schedule = parallel_segment_schedule


if __name__ == '__main__':
    main()
