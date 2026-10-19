"""Audit the closed MTP4 screen with independent native counters and retained attempts."""
import collections
import hashlib
import importlib.util
import json
from pathlib import Path
import resource
import runpy
import shutil
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[5]
BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'benchmarks/training_perf'))
from inference_adk_qat_readout import analyze, step_work
from inference_adk_qat_mtp_metrics import native_counter_evidence
from types import SimpleNamespace
from inference_adk_qat_initial_load_audit import run as offered_load


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def rows(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2) + '\n')


def audit_run():
    version, kind = '319', 'mtp4_M32_nsys'
    prep = BASE / 'preparation' / 'mtp4_M32_nsys_v319'
    manifest = read(prep / 'job.json')
    job = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / manifest['label']
    result = analyze(job)
    run = Path(result['run'])
    record = BASE / f'runs_{kind}_v{version}' / run.name
    if (prep / 'closed_audit.json').exists():
        raise ValueError('Closed audit already exists; preserve its original bytes')
    receipt = read(job / 'receipt.json')
    assert receipt['exit_code'] == 0 and not receipt['timed_out']
    assert read(job / 'job.json') == manifest
    for name in ('receipt.json', 'log.txt'):
        shutil.copyfile(job / name, record / name)
    hardware = read(record / 'hardware_artifact_manifest.json')
    assert all(Path(p).stat().st_size == r['bytes'] and sha(Path(p)) == r['sha256']
               for p, r in hardware.items())
    window = read(run / 'performance/window.json')
    begin, end = window['start_monotonic'], window['end_monotonic']
    assert end - begin == 120 and window['warmup_seconds'] == 480
    measurement = read(job / 'worker/measurement.json')
    fresh = step_work(run, begin, end)
    assert fresh == measurement['step_work'] and fresh['valid']
    spec = read(prep/'run_spec.json')
    assert all(header['speculation'] == 'mtp4' and header['async_scheduling']
        and header['committed_position_source_sha256'] == spec['prepared_sources_sha256']['inference_adk_qat_spec_scheduler.py']
        and header['storage_source_sha256'] == spec['prepared_sources_sha256']['inference_adk_qat_mmap_scheduler.py']
        for header in fresh['headers'])
    startup = dict(native_runner='V2', async_scheduling=True, speculation='mtp4',
        ledger_ranks=sorted(header['rank'] for header in fresh['headers']),
        serving_processes=read(record/'server_processes.json'),
        scope='Actual source-pinned ledger constructor guards require V2/MTP4/standard verifier/QAT/BF16. '
            'Retained native serving process snapshot precedes actor work.')
    assert not measurement['campaign_error']
    assert measurement['hardware']['all_six_DRAM_PCIe_coverage_passed']
    assert measurement['power_energy']['min_power_coverage'] >= .995
    assert all(r['error'] in ('CancelledError', 'KeyboardInterrupt') and r['finished_ns']/1e9 >= end-.1
               for r in measurement['provider_errors'] if r['finished_ns']/1e9 >= begin)
    all_monitors = [dict(r,source_file=str(path)) for path in run.rglob('compaction_monitor.jsonl') for r in rows(path)]
    monitors = [r for r in all_monitors if begin <= r['monotonic_ns']/1e9 <= end]
    assert sum(r['type'] == 'summary_completed' for r in monitors) == measurement['observed_completed_summaries']
    context_failures=[r for r in monitors if r['type']=='context_failure']
    assert len(context_failures)==measurement['observed_context_failures']
    task_errors=[r for r in rows(run/'progress.jsonl') if r['status']=='error' and window['campaign_start_monotonic']+r['benchmark_elapsed_seconds']>=begin]
    assert len(task_errors)==measurement['observed_task_errors']
    hosts = [r for r in rows(run / 'performance/host_resources.jsonl')
             if begin <= r['monotonic_ns']/1e9 <= end]
    first, last = hosts[0], hosts[-1]
    elapsed = (last['monotonic_ns'] - first['monotonic_ns'])/1e9
    pairs = lambda value: {k: int(v) for k, v in (line.split() for line in value.splitlines())}
    a, b = pairs(first['cpu_stat']), pairs(last['cpu_stat'])
    host = dict(observed_seconds=elapsed, average_cores=(b['usage_usec']-a['usage_usec'])/elapsed/1e6,
        throttled_periods=b['nr_throttled']-a['nr_throttled'], periods=b['nr_periods']-a['nr_periods'],
        throttle_usec=b['throttled_usec']-a['throttled_usec'],
        max_memory_GiB=max(r['memory_current'] for r in hosts)/2**30,
        min_free_disk_GiB=min(r['free_disk_bytes'] for r in hosts)/2**30)
    ma, mz = pairs(first['memory_stat']), pairs(last['memory_stat'])
    host['memory_counter_deltas'] = {k: mz[k]-ma[k] for k in
        ('pgscan','pgscan_direct','pgsteal','pgsteal_direct','pgfault','pgmajfault','workingset_refault_file')}
    host['memory_events_first'], host['memory_events_last'] = pairs(first['memory_events']), pairs(last['memory_events'])
    host['pressure'] = {}
    for field in ('memory_pressure', 'io_pressure'):
        pressure = lambda value: {s.split()[0]: int(s.split('total=')[1]) for s in value.splitlines()}
        left, right = pressure(first[field]), pressure(last[field])
        host['pressure'][field] = {k: dict(stall_seconds=(right[k]-left[k])/1e6,
            wall_pct=100*(right[k]-left[k])/1e6/elapsed) for k in left}
    servers = [r for r in rows(run/'performance/server_metrics.jsonl')
               if begin <= r['after']['monotonic_ns']/1e9 <= end]
    native_speculation = native_counter_evidence(servers)
    routes = []
    for rank in range(6):
        fields = {}
        for name in ('num_requests_running','num_requests_waiting','kv_cache_usage_perc','num_preemptions_total'):
            values = [v for r in servers for k,v in r.get('metrics',{}).items()
                      if k.startswith('vllm:'+name+'{') and f'engine="{rank}"' in k]
            if values:
                fields[name] = dict(samples=len(values), mean=statistics.mean(values),
                    min=min(values), max=max(values), first=values[0], last=values[-1])
        routes.append(dict(rank=rank, **fields))
    native = record / 'vllm_native.log'
    if not native.exists():
        original = run / 'tmp' / Path(read(record/'server_config.json')['native_server_log_path']).name
        native = record / 'vllm_native_recovered.log'
        command = ['docker','run','--rm','--pull=never','--network=none','--read-only',
            '--cap-drop=ALL','--user=0:0','--cpus=1','--memory=128m','--entrypoint=/usr/bin/env',
            '--mount',f'type=bind,src={original},dst=/native,readonly',
            'sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399']
        payload = subprocess.check_output(command+['/bin/cat','/native'],timeout=30)
        expected = subprocess.check_output(command+['/usr/bin/sha256sum','/native'],text=True,timeout=30).split()[0]
        assert hashlib.sha256(payload).hexdigest() == expected
        if native.exists():
            assert native.read_bytes() == payload
        else:
            native.write_bytes(payload)
            write(record/'native_log_recovery.json',dict(source=str(original),bytes=len(payload),sha256=expected,
                method='Read-only one-file Docker bind, original root-owned0600 file preserved; independent SHA256 readback.'))
    policies = []
    for line in native.read_text().splitlines():
        if 'native_prefill_reuse_policy' in line:
            policies.append(json.loads(line[line.index('{'):]))
    assert len(policies)==6 and len({p['pid'] for p in policies})==6
    prepared_spec=read(prep/'run_spec.json')
    for policy in policies:
        assert policy['default_enabled'] and policy['query_tile']==32 and policy['num_warps']==4
        assert policy['global_head_size']==512 and policy['query_heads']==8 and policy['KV_heads']==1
        assert policy['block_size']==16 and policy['min_query_length']==64
        assert policy['local_window']==[511,0] and policy['local_3D_threshold']==0
        assert policy['helper_sha256']==prepared_spec['prepared_sources_sha256']['inference_adk_qat_prefill_reuse.py']
        assert policy['source_sha256']==prepared_spec['prepared_sources_sha256']['inference_adk_qat_prefill_worker.py']
        assert policy['config_sha256']==prepared_spec['checkpoint_files']['config.json']['sha256']
        assert policy['backend_sha256']=='1057663d110e1d5229495a799027b27277c1eca325d5b6780fa2259afbf58a1a'
    spec = importlib.util.spec_from_file_location('retention_v120', BASE/'preparation/retain_and_audit_v120.py')
    retention = importlib.util.module_from_spec(spec); spec.loader.exec_module(retention)
    retention.RUN, retention.RECORD = run, record
    import retain_inference
    if 'actor_stderr.log' not in retain_inference.FILES:
        retain_inference.FILES += ('actor_stderr.log',)
    retention.main()
    offered_load(record/'episode_evidence_index.json', record/'context_occupancy_audit.json',
                 480, record/'initial_load_audit')
    from inference_adk_qat_nsys_gaps import readout
    from gpu_queue import UUIDS
    profile = readout(run/'nsys_capture/capture.sqlite')
    assert {row['uuid'] for row in profile['per_gpu']} == {uuid.removeprefix('GPU-') for uuid in UUIDS}
    assert len(profile['capture_details']) == len(profile['capture_clocks']) == 1
    details, clocks = profile['capture_details'][0], profile['capture_clocks'][0]
    capture_begin, capture_end = details['startTime'], details['stopTime']
    assert capture_begin == clocks['systemClockNs'] and 4.9e9 <= capture_end-capture_begin <= 5.5e9
    assert end*1e9 >= capture_end > capture_begin >= begin*1e9
    anchor = window['start_clocks']
    clock_error = abs((capture_begin-anchor['monotonic_ns'])-(clocks['utcEpochNs']-anchor['realtime_ns']))
    assert clock_error < 5_000_000
    capture_work = step_work(run, capture_begin/1e9, capture_end/1e9)
    assert capture_work['valid']
    nsight = {str(path):dict(bytes=path.stat().st_size, sha256=sha(path))
        for path in (run/'nsys_capture').rglob('*') if path.is_file()}
    write(record/'nsys_artifact_manifest.json', nsight)
    for path in (run/'nsys_capture').glob('*.json'):
        shutil.copyfile(path, record/('nsys_'+path.name))
    shutil.copyfile(run/'nsys_capture/native.log', record/'nsys_native.log')
    request = read(record/'kernel_profile_request.json')
    assert request['status'] == 200 and begin <= request['at'] < end
    write(prep/'nsys_gap_readout.json', profile)
    result.update(GPU_profile=profile, nsys_artifacts_verified=len(nsight),
        same_capture_step_work=capture_work, capture_clock_anchor_error_ns=clock_error,
        profile_clock=dict(capture_begin_monotonic=capture_begin/1e9,
            capture_end_monotonic=capture_end/1e9,
            capture_offset_into_measurement_seconds=capture_begin/1e9-begin,
            request_monotonic=request['at'], requested_timer_seconds=480+45,
            timer_origin='Campaign entry before collector setup; actual capture clocks are authoritative.'),
        profile_reader_source_sha256={str(path):sha(path) for path in (
            ROOT/'benchmarks/training_perf/inference_adk_qat_nsys_gaps.py',
            ROOT/'benchmarks/training_perf/inference_adk_qat_launch_gaps.py')})
    result.update(hardware_artifacts_verified=len(hardware), host=host,
        whole_job_seconds=receipt['wall_seconds'], sampled_routes=routes,
        native_speculation_counter_evidence=native_speculation,
        server_samples=len(servers), server_successful_samples=sum('metrics' in r for r in servers),
        server_errors=dict(collections.Counter(r.get('error') for r in servers if 'error' in r)),
        final_prefill_policy_headers=policies, startup_audit=startup, episode_evidence_index=read(record/'episode_evidence_index.json'),
        context_occupancy=read(record/'context_occupancy_audit.json'),
        initial_load=read(record/'initial_load_audit/completion.json'),
        sustained_600seconds=False, paired_quality_passed=False,
        valid_short_screen=not context_failures and not task_errors,
        measured_context_failures=context_failures,
        full_campaign_context_failures=[r for r in all_monitors if r['type']=='context_failure'],
        measured_task_failures=[{k:r[k] for k in ('instance_id','task_number','status','episode_directory') if k in r} for r in task_errors],
        audit_sources_sha256={str(p):sha(p) for p in (Path(__file__),
            BASE/'preparation/retain_and_audit_v120.py', ROOT/'benchmarks/retain_inference.py',
            ROOT/'benchmarks/training_perf/inference_adk_qat_readout.py',
            ROOT/'benchmarks/training_perf/inference_adk_qat_initial_load_audit.py',
            ROOT/'benchmarks/training_perf/inference_adk_qat_mtp_metrics.py',
            ROOT/'benchmarks/training_perf/test_inference_adk_qat_mtp_metrics.py')},
        limitation='Profiled120s dynamic-trajectory diagnostic after480s warmup. Actual5s capture and aligned clocks are authoritative. Full campaign context failures remain retained. No causal speedup, task accuracy or600s/all-ten-minute qualification.')
    write(prep/'closed_audit.json', result)
    runpy.run_path(str(BASE/'preparation/retain_and_audit_v321.py'), run_name='__main__')
    runpy.run_path(str(BASE/'preparation/retain_and_audit_v322.py'), run_name='__main__')
    print(json.dumps(dict(version=version, metrics=result['metrics'], host=host,
        policy_headers=len(policies), source_pins=result['source_pins_verified'],
        hardware_artifacts=len(hardware), native_MTP_exercised=native_speculation['all_six_ranks_exercised']),indent=2))
    return result


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_AS,(4*2**30,4*2**30))
    result = audit_run()
    audit = SimpleNamespace(RUN=Path(result['run']), RECORD=BASE/'runs_mtp4_M32_nsys_v319'/Path(result['run']).name)
