"""Audit the closed API6/B128 native profiled diagnostic without changing its original evidence."""
import collections
import hashlib
import json
from pathlib import Path
import shutil
import statistics

ROOT = Path(__file__).resolve().parents[5]
PREP = Path(__file__).resolve().parent / 'native_cpu12_server12_actor_b128_profile100_w240_m120_v57'
JOB = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/adk-e2b-qat-native-cpu12-server12-actor-b128-api6-p8192-profile100-20261017-v57'


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


if __name__ == '__main__':
    manifest, launch, receipt = [read(JOB / name) for name in ('job.json', 'launch.json', 'receipt.json')]
    assert receipt['exit_code'] == 0 and not receipt['timed_out']
    assert manifest['source_sha256'] == launch['source_sha256']
    assert all(digest(JOB / 'sources' / value) == value for value in manifest['source_sha256'].values())
    run = Path(read(JOB / 'worker/campaign_location.json')['directory'])
    records = PREP.parents[1] / 'runs_native_cpu12_server12_actor_b128_profile100_w240_m120_v57' / run.name
    assert records.is_dir()
    for name in ('receipt.json',):
        target = records / name
        if target.exists():
            assert target.read_bytes() == (JOB / name).read_bytes()
        else:
            shutil.copyfile(JOB / name, target)
    hardware = read(records / 'hardware_artifact_manifest.json')
    assert all(Path(path).stat().st_size == row['bytes'] and digest(Path(path)) == row['sha256']
               for path, row in hardware.items())
    window = read(run / 'performance/window.json')
    begin, end = window['start_monotonic'], window['end_monotonic']
    assert end - begin == 120 and window['warmup_seconds'] == 240
    m = read(JOB / 'worker/measurement.json')
    assert m['step_work']['valid'] and m['observed_task_errors'] == 0 and not m['campaign_error']
    assert m['hardware']['all_six_DRAM_PCIe_coverage_passed'] and m['power_energy']['min_power_coverage'] == 1
    assert all(row['error'] == 'CancelledError' and row['finished_ns'] / 1e9 >= end - .1
               for row in m['provider_errors'])
    monitors = [row for path in run.rglob('compaction_monitor.jsonl') for row in lines(path)
                if begin <= row['monotonic_ns'] / 1e9 <= end]
    summaries = [row for row in monitors if row['type'] == 'summary_completed']
    assert len(summaries) == m['observed_completed_summaries'] and summaries
    assert not any(row['type'] == 'context_failure' for row in monitors)
    hosts = [row for row in lines(run / 'performance/host_resources.jsonl')
             if begin <= row['monotonic_ns'] / 1e9 <= end]
    first, last = hosts[0], hosts[-1]
    stat = lambda row: dict((key, int(value)) for key, value in
                           (line.split() for line in row['cpu_stat'].splitlines()))
    a, b = stat(first), stat(last)
    seconds = (last['monotonic_ns'] - first['monotonic_ns']) / 1e9
    server = [row for row in lines(run / 'performance/server_metrics.jsonl')
              if begin <= row['after']['monotonic_ns'] / 1e9 <= end]
    routes = []
    for rank in range(6):
        values = lambda name: [v for row in server for key, v in row.get('metrics', {}).items()
            if key.startswith('vllm:' + name + '{') and f'engine="{rank}"' in key]
        routes.append(dict(rank=rank, **{name: dict(samples=len(v), mean=statistics.mean(v),
            minimum=min(v), maximum=max(v), first=v[0], last=v[-1]) for name in
            ('num_requests_running', 'num_requests_waiting', 'kv_cache_usage_perc', 'num_preemptions_total')
            if (v := values(name))}))
    profile = read(PREP / 'kernel_breakdown.json')
    assert {r['device'] for r in profile['per_gpu']} == set(range(6))
    assert all(digest(Path(r['trace'])) == r['sha256'] for r in profile['per_gpu'])
    quality = read(PREP.parent / 'paired_accuracy_v36/analysis.json')
    assert quality['all_1501_checkpoint_prompt_routing_decoding_matches'] and quality['verdict'] == 'inconclusive'
    audit = dict(profile=profile, quality_audit_sha256=digest(PREP.parent / 'paired_accuracy_v36/analysis.json'),
        audit_sources_sha256={str(p): digest(p) for p in (Path(__file__),
            ROOT / 'benchmarks/training_perf/inference_adk_qat_profile_readout.py',
            ROOT / 'benchmarks/training_perf/test_inference_adk_qat_profile_readout.py',
            PREP.parent / 'profile_readout_CPU_v23.txt',
            PREP.parent / 'profile_readout_original_trace_control_v23.json')}, run=str(run), source_pins_verified=len(manifest['source_sha256']),
        hardware_artifacts_verified=len(hardware), seconds=120, warmup_seconds=240,
        whole_job_seconds=receipt['wall_seconds'], useful_step_MFU=m['step_work'],
        completed_generation_tokens_per_second=m['completed_output_tokens_per_wall_second'],
        mean_six_board_watts=m['power_energy']['sum_mean_board_watts'],
        energy_joules=m['power_energy']['observed_power_integral_joules'],
        verified_summaries=summaries, context_failures=0,
        compaction_state_before=m['compaction_state_before'], compaction_state_after=m['compaction_state_after'],
        host=dict(observation_seconds=seconds, average_cores=(b['usage_usec']-a['usage_usec']) / seconds / 1e6,
            throttled_periods=b['nr_throttled']-a['nr_throttled'], periods=b['nr_periods']-a['nr_periods'],
            throttle_usec=b['throttled_usec']-a['throttled_usec'],
            max_memory_GiB=max(row['memory_current'] for row in hosts) / 2**30,
            min_free_disk_GiB=min(row['free_disk_bytes'] for row in hosts) / 2**30),
        server_samples=len(server), server_successful_samples=sum('metrics' in row for row in server),
        server_errors=dict(collections.Counter(row.get('error') for row in server if 'error' in row)),
        sampled_routes=routes, sustained_600seconds=False, paired_quality_passed=False,
        scope='Successful120second native profiled diagnostic only; profiler overhead included. Functional paired accuracy analysis remains inconclusive; no nonzero loss allowance adopted. Sampled server gauges do not establish continuous occupancy. '
              'Step counters and independent hardware/power observations cover the measured interval.')
    def pairs(value):
        return {key:int(number) for key,number in (line.split() for line in value.splitlines())}
    ma,mz=pairs(first['memory_stat']),pairs(last['memory_stat'])
    assert all(row['memory_max']==str(188*2**30) for row in hosts)
    def pressure(value):
        return {line.split()[0]:int(line.split('total=')[1]) for line in value.splitlines()}
    audit['host']['memory_cap_GiB']=188
    audit['host']['memory_counter_deltas']={key:mz[key]-ma[key] for key in ('pgscan','pgscan_direct','pgsteal','pgsteal_direct','pgfault','pgmajfault','workingset_refault_file')}
    audit['host']['memory_events_first']=pairs(first['memory_events'])
    audit['host']['memory_events_last']=pairs(last['memory_events'])
    audit['host']['pressure']={}
    for field in ('memory_pressure','io_pressure'):
        left,right=pressure(first[field]),pressure(last[field])
        audit['host']['pressure'][field]={key:dict(stall_seconds=(right[key]-left[key])/1e6,wall_pct=100*(right[key]-left[key])/1e6/seconds) for key in left}
    audit['PCIe_and_DRAM_per_GPU']={key:value['metrics'] for key,value in m['hardware']['per_gpu'].items()}
    affinity=read(run/'server_cpu_affinity.json');ready=read(run/'fork_ready.json')
    assert affinity['allowed_CPUs']==list(range(24)) and affinity['server_CPUs']==list(range(12))
    assert affinity['host_CPUs_before']==list(range(24)) and affinity['host_CPUs_during']==list(range(12,24))
    assert all(row['after']==list(range(12)) for row in affinity['threads'])
    assert ready['parent_CPUs']==list(range(12,24)) and ready['threads']==1 and not ready['cuda_initialized']
    actors=[json.loads(log.read_text(errors='replace').splitlines()[0]) for log in (run/'prior_attempts').rglob('actor_stderr.log') if log.stat().st_size]
    assert actors and all(row['type']=='actor_scheduler' and row['CPUs']==list(range(12,24)) and row['nice']==0 for row in actors)
    audit['verified_affinity']=dict(serving_bootstrap_TIDs=affinity['live_threads_verified'],observed_actor_starts=len(actors),server_CPUs=list(range(12)),actor_CPUs=list(range(12,24)),scope='Actual serving bootstrap snapshot and actor metadata. Tool inheritance is CPU-tested; no continuous per-thread affinity witness was recorded.')
    audit['scope']+=' Negative12/12CPU-isolation diagnostic: do not adopt it for MFU. Native QAT/BF16/B128/context/compaction and total24CPU budget are preserved. Dynamic task histories prevent a causal fixed-input speedup or equivalent-quality claim.'
    (PREP / 'closed_audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(json.dumps({k: v for k, v in audit.items() if k in ('source_pins_verified',
        'hardware_artifacts_verified', 'host', 'server_samples', 'server_successful_samples', 'server_errors')}))
