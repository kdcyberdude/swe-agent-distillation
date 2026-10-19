"""Reconstruct phase work and conditional bounds from the closed PP6 baseline."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT / 'benchmarks/training_perf'))
from inference_adk_flops import request_flops

HERE = Path(__file__).resolve().parent
OLD = ROOT / 'benchmarks/inference_records/performance/adk_inference_20m_20261016'
sources = [OLD / 'ten_minute/readout10_31b_qualified_native_v1.json',
    OLD / 'preparation/31b_qualified_native10m_phase_audit_v1.json',
    OLD / 'preparation/31b_concurrency2_screen_closed_audit_v1.json',
    ROOT / 'benchmarks/training_perf/research/inference_adk_31b_profile_screen_20261016_v1.json']
readout, phases, concurrency, old_profile = [json.loads(p.read_text()) for p in sources]
assert readout['valid_10minute_workload'] and readout['seconds'] == 600
ledger = readout['model_matrix_ledger']
work = readout['useful_matrix_MFU']
peak = sum(work['peak_TFLOPs_per_gpu']) * 1e12
prefill = sum(request_flops(ledger, r['work']['computed_prompt_tokens'], 0, 1)['total']
    for r in work['completed_request_work'])
decode = sum(r['work']['total'] for r in work['completed_request_work']) - prefill
assert prefill + decode == work['FLOPs_lower']
prefill_seconds = phases['completed_request_prefill_seconds']
decode_seconds = phases['completed_request_decode_seconds']
result = dict(completed=True, promoted=False, target_MFU_pct=50,
    target_requires_strictly_greater=True, target_window_seconds=600,
    target_requires_all_ten_minute_windows=True,
    reference_peak_TFLOPs=peak/1e12,
    baseline_MFU_lower_pct=work['BF16_reference_pct_lower'],
    baseline_MFU_upper_pct=work['BF16_reference_pct_upper'],
    baseline_completed_calls=readout['request_metrics']['completed_provider_calls'],
    completed_prefill_FLOPs=prefill, completed_decode_FLOPs=decode,
    prefill_fraction_of_completed_useful_work=prefill/(prefill+decode),
    completed_prefill_phase_reference_MFU_pct=100*prefill/(prefill_seconds*peak),
    completed_decode_phase_reference_MFU_pct=100*decode/(decode_seconds*peak),
    fixed_work_required_wall_seconds_at50pct=work['FLOPs_lower']/(.5*peak),
    fixed_work_required_speedup_to50pct=50/work['BF16_reference_pct_lower'],
    conditional_remove_all_completed_decode_MFU_lower_pct=100*work['FLOPs_lower']/((600-decode_seconds)*peak),
    conditional_remove_all_nonprovider_MFU_lower_pct=100*work['FLOPs_lower']/(phases['phase_seconds']['provider']*peak),
    baseline_power_watts=readout['power_energy']['sum_mean_board_watts'],
    baseline_prefill_tokens_per_server_second=readout['request_metrics']['computed_prefill_tokens_per_prefill_second'],
    baseline_decode_tokens_excluding_first_per_server_second=readout['request_metrics']['generation_tokens_excluding_first_per_decode_second'],
    historical_trace_topology=old_profile['contract'],
    concurrency2_frozen_gate_passed=concurrency['paired_frozen_screen_passed'],
    scope='Useful dense-equivalent BF16/FP32-accumulate matrix FLOPs, not INT4 hardware utilization. '
        'Phase work uses only49 wholly completed uncached calls; first sampled head belongs to prefill. '
        'In-flight work remains bounded in the original baseline. Infinite-decode and zero-nonprovider '
        'bounds hold every other measured span and completed-work mix fixed; these are conditional '
        'Amdahl calculations, not physical hardware limits or measured candidate improvements. '
        'Older TP2/PP3 trace does not characterize current qualified TP1/PP6 kernels. '
        'No thresholds, quality corpus, precision or workload changed.',
    source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
        [*sources, Path(__file__).resolve(), ROOT / 'benchmarks/training_perf/inference_adk_flops.py']})
target = HERE / 'qualified_baseline_first_principles_v1.json'
target.write_text(json.dumps(result, indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k not in ('source_sha256','scope','historical_trace_topology')}, indent=2))
