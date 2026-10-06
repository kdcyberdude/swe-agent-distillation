"""Isolated engineering27 performance candidate; requires a fresh admission.

No existing capacity proof or admission qualifies this new attention backend.
"""
from types import FunctionType
import qatrecomputed_engineering_update_v27 as _performance_previous
import qat_bf16_performance_policy_v1 as performance_factory
from qat_length_bucket_schedule_v1 import parallel_segment_schedule as bucket_schedule

for name, value in _performance_previous.__dict__.items():
    if not name.startswith('__'):
        globals()[name] = value

factory = performance_factory
SOURCE_RECORD = ROOT / 'grpo_workstation_lab/reports/qatrecomputed_engineering_performance_v1_CPU_candidate.json'
ADMISSIONS = ROOT / 'grpo_workstation_lab/orchestration/genuine_K6_engineering_performance_admissions_v1.json'
CONTRACT = {**CONTRACT, 'kind': 'genuine_K6_engineering_performance_v1',
    'schedule': 'length_bucketed_real_segments_tail_2token_padding',
    'attention_backend': 'gemma_kv_accumulator_attention_v1',
    'KV_accumulator_limit_bytes': 128 * 1024**2,
    'KV_accumulator_GPU_reserve_bytes': 512 * 1024**2}

for name, value in _performance_previous.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _performance_previous.__dict__:
        code = value.__code__
        if name == 'require_execution_admission':
            code = code.replace(co_consts=tuple('qat_bf16_performance_policy_v1'
                if item == 'qat_bf16_recomputed_policy_v25' else item
                for item in code.co_consts))
        bound = FunctionType(code, globals(), value.__name__, value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = bound

parallel_segment_schedule = serialized_segment_schedule = bucket_schedule


if __name__ == '__main__':
    main()
