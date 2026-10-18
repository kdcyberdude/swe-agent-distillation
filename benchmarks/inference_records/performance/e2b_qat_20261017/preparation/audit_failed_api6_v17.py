"""Verify the failed diagnostic without changing its receipt or qualification."""
import collections
import csv
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[5]
BASE = Path(__file__).resolve().parents[1]
JOB = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/adk-e2b-qat-fork-api6-b128-p8192-w240-m120-20261017-v17'
PREP = BASE / 'preparation/fork_api6_b128_p8192_w240_m120_v17'
read = lambda p: json.loads(p.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


if __name__ == '__main__':
    job, launch, receipt = [read(JOB / name) for name in ('job.json', 'launch.json', 'receipt.json')]
    assert receipt['exit_code'] == 1 and not receipt['timed_out']
    assert job['source_sha256'] == launch['source_sha256']
    assert all(sha(JOB / 'sources' / value) == value for value in job['source_sha256'].values())
    run = Path(read(JOB / 'worker/campaign_location.json')['directory'])
    records = BASE / 'runs_fork_api6_b128_p8192_w240_m120_v17' / run.name
    m = read(JOB / 'worker/measurement.json')
    assert m['campaign_error'] and not m['valid_600second_window'] and m['step_work']['valid']
    assert m['seconds'] == 120 and m['measurement_warmup_seconds'] == 240
    assert m['observed_context_failures'] == 0 and m['observed_completed_summaries'] == 29
    assert m['hardware']['all_six_DRAM_PCIe_coverage_passed'] and m['power_energy']['min_power_coverage'] == 1
    hardware = read(records / 'hardware_artifact_manifest.json')
    assert all(Path(p).stat().st_size == row['bytes'] and sha(Path(p)) == row['sha256']
               for p, row in hardware.items())
    partials = [dict(episode=path.parent.name, **{k: value.get(k) for k in
        ('task_number', 'instance_id', 'status', 'error', 'elapsed_seconds')})
        for path in (run / 'episodes').glob('*/result.json') if (value := read(path))]
    rows = []
    for gpu, value in m['hardware']['per_gpu'].items():
        power = m['power_energy']['per_gpu'][gpu]
        rows.append(dict(gpu=gpu, mean_board_watts=power['board_power_watts']['mean'],
            energy_joules=power['board_power_watts']['integral'],
            DRAM_read_GB_s=value['metrics']['DRAM Read Bandwidth [Throughput %]']['mean_GB_s'],
            DRAM_write_GB_s=value['metrics']['DRAM Write Bandwidth [Throughput %]']['mean_GB_s'],
            PCIe_RX_NVML_KB_s=power['pcie']['pcie_rx_nvml_kb_s']['mean'],
            PCIe_TX_NVML_KB_s=power['pcie']['pcie_tx_nvml_kb_s']['mean']))
    with (PREP / 'per_gpu_bandwidth_power.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
    shutil.copyfile(JOB / 'receipt.json', records / 'receipt.json')
    result = dict(run=str(run), source_pins_verified=len(job['source_sha256']),
        hardware_artifacts_verified=len(hardware), useful_MFU=m['step_work'],
        completed_generation_tokens_per_second=m['completed_output_tokens_per_wall_second'],
        mean_six_board_watts=m['power_energy']['sum_mean_board_watts'],
        energy_joules=m['power_energy']['observed_power_integral_joules'],
        aggregate_DRAM_read_GB_s=sum(row['DRAM_read_GB_s'] for row in rows),
        aggregate_DRAM_write_GB_s=sum(row['DRAM_write_GB_s'] for row in rows),
        context_failures=0, completed_summaries=29, final_compaction_threshold=17000,
        original_summary=read(run / 'summary.json'), unarchived_partial_episodes=partials,
        unarchived_statuses=dict(collections.Counter(p['status'] for p in partials)),
        whole_job_seconds=receipt['wall_seconds'], campaign_error=m['campaign_error'],
        qualified=False, paired_quality_passed=False,
        scope='Failed120second diagnostic; actual logical work and hardware are verified, '
              'but the controller failed during deadline cleanup. Partial episodes omitted from '
              'progress remain retained separately. Original summary/receipt/measurement bytes are unchanged.')
    (PREP / 'failed_diagnostic_audit.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k in ('source_pins_verified',
        'hardware_artifacts_verified', 'mean_six_board_watts', 'energy_joules',
        'aggregate_DRAM_read_GB_s', 'aggregate_DRAM_write_GB_s', 'unarchived_statuses', 'qualified')}))
