"""Unchanged parallel update18 with source-bound native Marlin base forwards."""

from types import FunctionType
import qat_recomputed_serial_update_v18 as _frozen18
import qat_bf16_recomputed_policy_v21 as factory

for name, value in _frozen18.__dict__.items():
    if not name.startswith('__') and name != 'factory':
        globals()[name] = value

SOURCE_RECORD = ROOT / 'grpo_workstation_lab/reports/qat_recomputed_serial_update_v21_CPU_candidate.json'
ADMISSIONS = ROOT / 'grpo_workstation_lab/orchestration/recomputed_serial_learner_admissions_v21.json'
CONTRACT = {**CONTRACT, 'kind': 'qat_recomputed_serial_update_v21',
            'native_base_projection_forward': 'Marlin_uint4b8_group32_BF16_fused_QKV_gate_up',
            'native_base_projection_input_gradient': 'dense_effective_BF16_fixed_base_VJP',
            'native_base_projection_count': 410,
            'native_QKV_group_count': 60,
            'native_gate_up_group_count': 60,
            'native_marlin_use_fp32_reduce': True,
            'native_marlin_use_atomic_add': False,
            'native_gpu_cache_scope': 'one_current_layer',
            'native_projection_prompt_M': 1024, 'native_projection_generated_M': 8,
            'native_projection_geometry': 'source_bound_logical_prompt_decode',
            'native_projection_physical_actor_prefill_M_proved': False,
            'native_projection_saved_weight_scope': 'one_per_existing_projection_input_chunk'}

for name, value in _frozen18.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _frozen18.__dict__:
        bound = FunctionType(value.__code__, globals(), value.__name__,
                             value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = bound

serialized_segment_schedule = parallel_segment_schedule


if __name__ == '__main__':
    main()
