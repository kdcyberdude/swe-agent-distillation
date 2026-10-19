"""Project comparable source-pinned scalar metrics; no trajectory or quality equivalence is assumed."""
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = BASE.parents[4]

def read(path):
    return json.loads(path.read_text())

def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

rows = []
for name, receipt in [
    ('native archives', BASE / 'host_supply_restored_v476/closed_audit_v478.json'),
    ('private snapshot cache', BASE / 'snapshot_cached_v500/closed_audit_v502_cache.json'),
    ('immutable Git packs', BASE / 'shared_git_loaded_v504/closed_audit_v505.json'),
    ('immutable Git packs with P16384', BASE / 'prefill16384_v502_cache/closed_audit_P16384_v502_cache.json'),
    ('combined private cache and Git packs with P16384', HERE / 'closed_audit_v521.json')]:
    audit = read(receipt)
    metrics = audit['metrics']
    source = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / metrics['label'] / 'worker/measurement.json'
    measurement = read(source)
    assert sha(source) == audit['measurement_sha256']
    steps = measurement['step_work']
    assert steps['valid'] and measurement['seconds'] == metrics['seconds'] == 120
    assert metrics['warmup_seconds'] == 480
    assert steps['lower_pct'] == metrics['observed_step_MFU_pct_lower']
    assert steps['upper_pct'] == metrics['observed_step_MFU_pct_upper']
    assert measurement['hardware']['all_six_DRAM_PCIe_coverage_passed']
    assert measurement['power_energy']['min_power_coverage'] >= .995
    assert math.isclose(metrics['mean_board_watts'] * 120, metrics['energy_joules'], rel_tol=1e-12)
    pcie = measurement['power_energy']['per_gpu']
    rows.append(dict(name=name, label=metrics['label'], seconds=120, warmup_seconds=480,
        MFU_pct_lower=steps['lower_pct'], MFU_pct_upper=steps['upper_pct'],
        uncached_prefill_tokens_s=steps['uncached_prefill_tokens_per_wall_second'],
        sampled_output_tokens_s=steps['sampled_tokens_per_wall_second'],
        completed_call_prefill_tokens_s=metrics['uncached_prefill_tokens_per_wall_second'],
        completed_call_output_tokens_s=metrics['generated_tokens_per_wall_second'],
        board_W=metrics['mean_board_watts'], board_J=metrics['energy_joules'],
        DRAM_read_GB_s=metrics['aggregate_DRAM_read_GB_s'], DRAM_write_GB_s=metrics['aggregate_DRAM_write_GB_s'],
        PCIe_RX_NVML_kB_s=sum(pcie[str(rank)]['pcie']['pcie_rx_nvml_kb_s']['mean'] for rank in range(6)),
        PCIe_TX_NVML_kB_s=sum(pcie[str(rank)]['pcie']['pcie_tx_nvml_kb_s']['mean'] for rank in range(6)),
        measured_context_errors=metrics['context_failures'], measured_task_errors=metrics['task_errors'],
        campaign_task_errors=metrics.get('campaign_task_errors'), valid_short_screen=audit['valid_short_screen'],
        actual_prompt_min=metrics['actual_prompt_min'], actual_prompt_max=metrics['actual_prompt_max'],
        quality_qualified=False, sustained_600seconds=False,
        sources={str(receipt):sha(receipt),str(source):sha(source)}))
result = dict(passed=True, rows=rows, generator_sha256=sha(Path(__file__)),
    scope='All six GPUs and same per-screen120second wall interval after480seconds warmup. '
        'Useful work uses original native committed-position lower/upper policy and1124.1TF/s '
        'BF16/FP32-accumulate aggregate peak. Native-step and completed-call token cohorts are '
        'kept separate. PCIe retains original NVML kB/s units without a unit conversion. '
        'Dynamic actor trajectories differ; these observations establish no causal speedup, '
        'equal work, useful uniformly-full32K occupancy, quality or sustained50% result. '
        'Native-archive screen retains its measured context failures. Combined candidate is closed and not promoted.')
target = HERE / 'closed_screen_tracker.json'
with target.open('x') as stream:
    stream.write(json.dumps(result,indent=2) + '\n')
print(json.dumps([dict(name=r['name'],MFU=r['MFU_pct_lower'],prefill=r['uncached_prefill_tokens_s'],sampled=r['sampled_output_tokens_s'],W=r['board_W'],valid=r['valid_short_screen']) for r in rows],indent=2))
