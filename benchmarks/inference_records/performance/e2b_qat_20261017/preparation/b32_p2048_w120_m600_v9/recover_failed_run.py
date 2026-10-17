"""Recover diagnostic metrics from the failed v9 deadline cleanup; never qualify it."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[5] / 'training_perf'))
from inference_adk_qat_run import measurement

ROOT = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_b32_p2048_w120_m600_v9/runs/20261017T162417Z-69956941')
JOB = Path('benchmarks/results/training_perf/gpu_queue/jobs/adk-e2b-qat-b32-p2048-w120-m600-20261017-v9')
OUT = Path('benchmarks/inference_records/performance/e2b_qat_20261017/runs_b32_p2048_w120_m600_v9') / ROOT.name
raw = ROOT / 'performance/window.json'
summary = json.loads((ROOT / 'summary.json').read_text())
receipt = json.loads((JOB / 'receipt.json').read_text())
w = json.loads(raw.read_text())
assert receipt['exit_code'] == 1 and not receipt['timed_out']
assert summary['budget_exhausted'] and summary['measured_minutes'] == summary['budget_minutes'] == 12
assert w['warmup_seconds'] == 120
end = w['campaign_start_monotonic'] + summary['measured_minutes'] * 60
assert w['cleanup_before']['monotonic_ns'] / 1e9 >= end
w.update(end_monotonic=end, measured_seconds=600, campaign_seconds=720, budget_exhausted=True,
         campaign_error='RuntimeError: ADK worker did not exit after its timeout grace period')
result = measurement(ROOT, json.loads((ROOT / 'config.json').read_text()), window=w)
result['compaction_state_after'] = json.loads((OUT / 'compaction_state.json').read_text())
assert not result['valid_600second_window']
(OUT / 'recovered_diagnostic_measurement.json').write_text(json.dumps(result, indent=2) + '\n')
(OUT / 'derived_window.json').write_text(json.dumps(w, indent=2) + '\n')
(OUT / 'recovery_provenance.json').write_text(json.dumps(dict(raw_window_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),
    derivation='Start plus pinned 12-minute campaign budget, witnessed by retained exhausted summary and later cleanup clock. Original window bytes are unchanged.',
    qualified=False, queue_exit_code=receipt['exit_code']), indent=2) + '\n')
for source, name in ((raw, 'original_window.json'), (JOB / 'receipt.json', 'receipt.json'),
                     (JOB / 'worker/host_resource_snapshots.jsonl', 'host_resource_snapshots.jsonl')):
    shutil.copyfile(source, OUT / name)
power = result['power_energy']
print(json.dumps(dict(step_mfu=(result['step_work']['lower_pct'], result['step_work']['upper_pct']),
    prefill=result['step_work']['uncached_prefill_tokens_per_wall_second'],
    sampled=result['step_work']['sampled_tokens_per_wall_second'],
    completed_generation=result['completed_output_tokens_per_wall_second'],
    watts=power['sum_mean_board_watts'], energy_joules=power['observed_power_integral_joules'],
    hardware_coverage=result['hardware']['all_six_DRAM_PCIe_coverage_passed'],
    context_failures=result['observed_context_failures'], completed_summaries=result['observed_completed_summaries'],
    valid=result['valid_600second_window']), indent=2))
