"""Audit the closed MTP2 screen with independent native counters and retained attempts."""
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
from inference_adk_qat_mtp2_fd_adk import validate_joint
from types import SimpleNamespace
from inference_adk_qat_initial_load_audit import run as offered_load
from inference_adk_native_graph_config import audit as graph_config_audit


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
    version, kind = '608', 'native_MTP2_graphnode_nsys5_fd'
    prep = BASE / 'preparation' / 'native_MTP2_graphnode_nsys5_fd_v608'
    manifest = read(prep / 'job.json')
    job = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / manifest['label']
    result = analyze(job)
    run = Path(result['run'])
    record = BASE / f'runs_{kind}_v{version}' / run.name
    if (prep / 'closed_diagnostic_v608.json').exists():
        raise ValueError('Closed audit already exists; preserve its original bytes')
    receipt = read(job / 'receipt.json')
    assert receipt['exit_code'] == 0 and not receipt['timed_out']
    descriptor = read(job/'descriptor_admission.json')
    assert descriptor['actor_lanes'] == 768 and descriptor['descriptor_demand_bound'] == 2560
    assert descriptor['soft_limit'] == descriptor['after'][0] == 4096
    assert descriptor['before'][1] == descriptor['after'][1]
    shutil.copyfile(job/'descriptor_admission.json',record/'descriptor_admission.json')
    result['actual_descriptor_admission'] = descriptor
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
    assert all(header['speculation'] == 'mtp2' and header['async_scheduling']
        and header['committed_position_source_sha256'] == spec['prepared_sources_sha256']['inference_adk_qat_spec_scheduler.py']
        and header['storage_source_sha256'] == spec['prepared_sources_sha256']['inference_adk_qat_mmap_scheduler.py']
        for header in fresh['headers'])
    startup = dict(native_runner='V2', async_scheduling=True, speculation='mtp2',
        ledger_ranks=sorted(header['rank'] for header in fresh['headers']),
        serving_processes=read(record/'server_processes.json'),
        scope='Actual source-pinned ledger constructor guards require V2/MTP2/standard verifier/QAT/BF16. '
            'Retained native serving process snapshot precedes actor work.')
    assert not measurement['campaign_error']
    assert measurement['hardware']['all_six_DRAM_PCIe_coverage_passed']
    assert measurement['power_energy']['min_power_coverage'] >= .995
    assert all(r['error'] in ('CancelledError', 'KeyboardInterrupt') and r['finished_ns']/1e9 >= end-.1
               for r in measurement['provider_errors'] if r['finished_ns']/1e9 >= begin)
    all_monitors = [r for path in run.rglob('compaction_monitor.jsonl') for r in rows(path)]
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
                      if k.startswith('vllm:'+name+'{') and f'engine="{rank}"' in k.replace(chr(92), '')]
            if values:
                fields[name] = dict(samples=len(values), mean=statistics.mean(values),
                    min=min(values), max=max(values), first=values[0], last=values[-1])
        routes.append(dict(rank=rank, **fields))
    native = run/'nsys_capture/native.log'
    assert native.is_file()
    shutil.copyfile(native,record/'nsys_native.log')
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
    query5_policies = []
    for line in native.read_text().splitlines():
        if 'native_query5_reuse_policy' in line:
            query5_policies.append(json.loads(line[line.index('{'):]))
    assert len(query5_policies) == 6 and {p['pid'] for p in query5_policies} == {p['pid'] for p in policies}
    shortlist = read(prep.parent / 'query5_range_v346/shortlist_v348.json')
    for policy in query5_policies:
        assert policy['default_enabled'] and policy['eligible_capability'] == [12, 0]
        assert policy['qualified_context_counts'] == shortlist['qualified_context_counts']
        assert policy['max_query_length'] == 5 and policy['global_head_size'] == 512
        assert policy['query_heads'] == 8 and policy['KV_heads'] == 1 and policy['block_size'] == 16
        assert policy['query_tile'] == 32 and policy['num_warps'] == 4
        assert policy['helper_sha256'] == prepared_spec['prepared_sources_sha256']['inference_adk_qat_query5_tile.py']
        assert policy['policy_source_sha256'] == prepared_spec['prepared_sources_sha256']['inference_adk_qat_query5_policy.py']
        assert policy['source_sha256'] == prepared_spec['prepared_sources_sha256']['inference_adk_qat_mtp_query5_worker.py']
        assert policy['selection_sha256'] == sha(prep.parent / 'query5_range_v346/shortlist_v348.json')
    witness = Path(prepared_spec['query5_model_witness'])
    assert sha(witness) == prepared_spec['query5_model_witness_sha256'] and read(witness)['witness_passed']
    actual_config = read(run / 'config.json')
    assert actual_config['cpu_threads'] == 26 and actual_config['workspace_setup_slots'] == 16
    assert actual_config['memory_gib'] == 200
    flags = actual_config['vllm_extra_args']
    assert flags == read(Path(prepared_spec['prepared'])/'run-config.json')['vllm_extra_args']
    assert flags[flags.index('--max-num-batched-tokens')+1] == '32768'
    actual_server = read(record/'server_config.json')
    assert actual_server['vllm_extra_args'] == flags
    command = actual_server['server_command']
    assert command[command.index('--max-num-batched-tokens')+1] == '32768'
    assert flags.count('--watermark') == command.count('--watermark') == 1
    assert flags[flags.index('--watermark')+1] == command[command.index('--watermark')+1] == '0.03'
    result['native_watermark_CLI'] = .03
    result['native_watermark_scope'] = 'Actual run/server CLI plus pinned native parser/config/allocator source. No independent live scheduler field readback; counters and work guards remain required.'
    budget_lines = [line for line in native.read_text().splitlines()
        if 'Chunked prefill is enabled with max_num_batched_tokens=' in line]
    assert len(budget_lines) == 7 and all('max_num_batched_tokens=32768.' in line for line in budget_lines)
    assert actual_config['gpu_memory_utilization'] == .97
    assert actual_server['gpu_memory_utilization'] == .97
    assert float(command[command.index('--gpu-memory-utilization')+1]) == .97
    memory_headers = [line for line in native.read_text().splitlines()
        if 'CUDA graph memory profiling is enabled' in line]
    assert len(memory_headers) == 6 and all('--gpu-memory-utilization=0.9700' in line for line in memory_headers)
    result['actual_memory_fraction'] = .97
    result['native_graph_memory_profiling_headers'] = memory_headers
    preparation = read(BASE/'preparation/native_MTP2_P32768_CG640_mem97_wm3_fd_v502_cache/CPU_preparation.json')
    assert read(prep/'CPU_preparation.json')['configuration_exact_inverse']
    assert read(prep/'CPU_preparation.json')['Docker_bind_exact_inverse']
    assert read(prep/'CPU_node_reader_admission.json')['passed']
    assert preparation['configuration_exact_inverse']
    result['actual_native_graph_config'] = graph_config_audit(
        preparation['compilation_config'], flags, command, native.read_text())
    validate_joint(prepared_spec)
    expected_speculation = dict(method='mtp', model='/assistant', num_speculative_tokens=2,
        quantization=None, rejection_sample_method='standard')
    assert json.loads(flags[flags.index('--speculative-config')+1]) == expected_speculation
    assert json.loads(command[command.index('--speculative-config')+1]) == expected_speculation
    assert flags[flags.index('--scheduler-cls')+1] == 'inference_adk_qat_mtp_scheduler.MtpObservedScheduler'
    binding = read(job/'native_entry_binding.json')
    assert binding['selected_native_draft_tokens'] == 2 and binding['exact_original_AST_inverse']
    assert binding['matching_joint_witness_verified'] and binding['descriptor_admit_function_reused']
    assert binding['original_source_sha256'] == prepared_spec['shared_git_entry_source_sha256']
    shutil.copyfile(job/'native_entry_binding.json', record/'native_entry_binding.json')
    result['actual_native_MTP_depth'] = 2
    result['actual_native_entry_binding'] = binding
    result['actual_native_token_budget'] = 32768
    result['native_token_budget_headers'] = budget_lines
    assert all(int(r['cpu_max'].split()[0]) == 26 * int(r['cpu_max'].split()[1]) for r in hosts)
    bootstrap_headers = [json.loads(line) for line in (run / 'fork_server.log').read_text().splitlines()
                         if line.startswith('{') and '"type": "native_pip_seed"' in line]
    assert len(bootstrap_headers) == 1
    assert bootstrap_headers[0]['manifest_sha256'] == prepared_spec['native_pip_seed_manifest_sha256']
    assert bootstrap_headers[0]['path'] == '/native-pip-seed'
    shared_headers = [json.loads(line) for line in (run / 'fork_server.log').read_text().splitlines()
                      if line.startswith('{') and '"type": "shared_git_seed"' in line]
    assert len(shared_headers) == 1 and shared_headers[0]['path'] == '/git-seed'
    assert shared_headers[0]['manifest_sha256'] == prepared_spec['shared_git_seed_manifest_sha256']
    seed = Path(actual_config['shared_git_seed'])
    assert sha(seed / 'manifest.json') == prepared_spec['shared_git_seed_manifest_sha256']
    seed_manifest = read(seed / 'manifest.json')
    assert all(sha(seed / name) == row['sha256'] and (seed / name).stat().st_size == row['bytes']
        and (seed / name).stat().st_mode & 0o777 == row['mode']
        for name, row in seed_manifest['files'].items())
    result['shared_git_bootstrap_headers'] = shared_headers
    result['shared_git_seed_files_verified_after_run'] = len(seed_manifest['files'])
    result['shared_git_seed_bytes_verified_after_run'] = sum(row['bytes'] for row in seed_manifest['files'].values())
    ready = read(run / 'fork_ready.json')
    assert ready['threads'] == 1 and not ready['cuda_initialized'] and ready['capacity'] == 768
    result['native_bootstrap_headers'] = bootstrap_headers
    result['actual_cpu_quota_cores'] = 26
    result['actual_setup_slots'] = 16
    result['query5_startup_policy_headers'] = query5_policies
    result['query5_runtime_selection_counts_recorded'] = False
    result['query5_limitations'] = 'Actual six-worker source/default guards, not final per-call selection counts. Prior full-model eager witness exercises count64 on5090 and native4090; operation graph gates are separate. No loaded-graph output equivalence or task-quality promotion.'
    spec = importlib.util.spec_from_file_location('retention_v120', BASE/'preparation/retain_and_audit_v120.py')
    retention = importlib.util.module_from_spec(spec); spec.loader.exec_module(retention)
    retention.RUN, retention.RECORD = run, record
    import retain_inference
    if 'actor_stderr.log' not in retain_inference.FILES:
        retain_inference.FILES += ('actor_stderr.log',)
    retention.main()
    offered_load(record/'episode_evidence_index.json', record/'context_occupancy_audit.json',
                 480, record/'initial_load_audit')
    result.update(hardware_artifacts_verified=len(hardware), host=host,
        whole_job_seconds=receipt['wall_seconds'], sampled_routes=routes,
        native_speculation_counter_evidence=native_speculation,
        server_samples=len(servers), server_successful_samples=sum('metrics' in r for r in servers),
        server_errors=dict(collections.Counter(r.get('error') for r in servers if 'error' in r)),
        final_prefill_policy_headers=policies, startup_audit=startup, episode_evidence_index=read(record/'episode_evidence_index.json'),
        context_occupancy=read(record/'context_occupancy_audit.json'),
        initial_load=read(record/'initial_load_audit/completion.json'),
        sustained_600seconds=False, paired_quality_passed=False,
        valid_short_screen=False,
        measured_context_failures=context_failures,
        full_campaign_context_failures=[r for r in all_monitors if r['type']=='context_failure'],
        measured_task_failures=[{k:r[k] for k in ('instance_id','task_number','status','episode_directory') if k in r} for r in task_errors],
        audit_sources_sha256={str(p):sha(p) for p in (Path(__file__),
            BASE/'preparation/retain_and_audit_v120.py', ROOT/'benchmarks/retain_inference.py',
            ROOT/'benchmarks/training_perf/inference_adk_qat_readout.py',
            ROOT/'benchmarks/training_perf/inference_adk_qat_initial_load_audit.py',
            ROOT/'benchmarks/training_perf/inference_adk_qat_mtp_metrics.py',
            ROOT/'benchmarks/training_perf/test_inference_adk_qat_mtp_metrics.py')},
        limitation='Short120s dynamic-trajectory screen after480s warmup. First-offered coverage does not prove continuous supply. No task accuracy or equivalent-work speedup claim; no600s/all-ten-minute qualification.')
    campaign_preemptions = {}
    for rank in range(6):
        values = [value for row in rows(run/'performance/server_metrics.jsonl')
            for key,value in row.get('metrics',{}).items()
            if key.startswith('vllm:num_preemptions_total{') and f'engine="{rank}"' in key.replace(chr(92),'')]
        assert values and all(right >= left for left,right in zip(values,values[1:]))
        campaign_preemptions[str(rank)] = values[-1]-values[0]
    result['campaign_preemptions_by_rank'] = campaign_preemptions
    assert not any(campaign_preemptions.values())
    assert not result['full_campaign_context_failures'] and not result['metrics']['campaign_task_errors']
    from inference_adk_qat_nsys_nodes import readout
    from gpu_queue import UUIDS
    profile = readout(run/'nsys_capture/capture.sqlite')
    assert {row['uuid'] for row in profile['per_gpu']} == {uuid.removeprefix('GPU-') for uuid in UUIDS}
    assert all(row['kernel_records'] > 0 for row in profile['per_gpu'])
    details, clocks = profile['capture_details'][0], profile['capture_clocks'][0]
    capture_begin, capture_end = details['startTime'], details['stopTime']
    assert capture_begin == clocks['systemClockNs'] and 4.9e9 <= capture_end-capture_begin <= 5.5e9
    assert begin*1e9 <= capture_begin < capture_end <= end*1e9
    clock_anchor = window['start_clocks']
    clock_error = abs((capture_begin-clock_anchor['monotonic_ns'])-(clocks['utcEpochNs']-clock_anchor['realtime_ns']))
    assert clock_error < 5_000_000
    capture_work = step_work(run,capture_begin/1e9,capture_end/1e9)
    assert capture_work['valid']
    request = read(record/'kernel_profile_request.json')
    assert request['status'] == 200 and begin <= request['at'] < end
    timer_binding = read(job/'profile_window_binding.json')
    timer_proof = read(prep/'CPU_profile_window_admission.json')
    timer_source = ROOT/'benchmarks/training_perf/inference_adk_qat_profile_window.py'
    assert timer_binding['original_controller_sha256'] == prepared_spec['profile_controller_source_sha256']
    assert timer_binding['override_source_sha256'] == sha(timer_source) == manifest['source_sha256'][str(timer_source)]
    assert timer_binding['derived_AST_sha256'] == timer_proof['derived_run_AST_sha256']
    assert timer_binding['exact_original_AST_inverse'] and timer_binding['live_module_globals_preserved']
    arm = read(run/'kernel_profile_arm.json')
    schedule = read(run/'kernel_profile_schedule.json')
    assert arm['controller_binding'] == timer_binding
    assert arm['source_sha256'] == sha(timer_source)
    assert arm['offset_seconds'] == 20 and arm['trace_seconds'] == 5
    for key in ('campaign_start_monotonic','start_monotonic','warmup_seconds'):
        assert schedule['window'][key] == window[key]
    assert schedule['target_monotonic'] == request['target_monotonic'] == begin+20
    assert schedule['planned_end_monotonic'] == request['planned_end_monotonic'] == end
    assert request['window_start_monotonic'] == begin
    assert begin+20 <= request['requested_at'] <= begin+22
    assert arm['at'] <= schedule['observed_at'] <= request['requested_at'] <= request['at']
    for name in ('kernel_profile_arm.json','kernel_profile_schedule.json'):
        shutil.copyfile(run/name,record/name)
    shutil.copyfile(job/'profile_window_binding.json',record/'profile_window_binding.json')
    result['recorded_window_profile_binding'] = dict(binding=timer_binding,arm=arm,schedule=schedule,request=request)
    config = read(Path(prepared_spec['prepared'])/'nsys_config.json')
    assert sha(Path(prepared_spec['prepared'])/'nsys_config.json') == prepared_spec['prepared_sources_sha256']['nsys_config.json']
    expected = read(prep/'prepared_sources/nsys_config.json')
    assert config == expected and config['flags'].count('--cuda-graph-trace=node') == 1
    actual_command = read(run/'nsys_capture/command.json')
    assert actual_command[0:2] == ['/nsys/bin/nsys','profile']
    assert actual_command[2:2+len(config['flags'])] == config['flags']
    assert flags.count('--profiler-config') == command.count('--profiler-config') == 1
    assert json.loads(flags[flags.index('--profiler-config')+1]) == dict(profiler='cuda')
    assert json.loads(command[command.index('--profiler-config')+1]) == dict(profiler='cuda')
    assert read(run/'nsys_capture/profiler_done.json')['exit_code'] == 0
    supervisor_receipts = {}
    for name in ('target_done.json','wrapper_done.json'):
        path = run/'nsys_capture'/name
        supervisor_receipts[name] = dict(present=path.exists(), value=read(path) if path.exists() else None)
        if path.exists():
            value = read(path)
            if name == 'target_done.json':
                assert value['exit_code'] == 0
            else:
                assert value['profiler_exit_code'] == value['native']['exit_code'] == 0
    result['optional_supervisor_receipts'] = supervisor_receipts
    nsight = {str(path):dict(bytes=path.stat().st_size,sha256=sha(path))
        for path in (run/'nsys_capture').rglob('*') if path.is_file()}
    write(record/'nsys_artifact_manifest.json',nsight)
    for path in (run/'nsys_capture').glob('*.json'):
        shutil.copyfile(path,record/('nsys_'+path.name))
    write(prep/'node_profile_v611.json',profile)
    result.update(diagnostic_only=True,performance_qualified=False,quality_qualified=False,
        qualified_MFU_pct=None,original_whole_window_work_valid=fresh['valid'],
        GPU_profile=profile,same_capture_step_work=capture_work,nsys_artifacts_verified=len(nsight),
        capture_clock_anchor_error_ns=clock_error,
        profile_clock=dict(capture_begin_monotonic=capture_begin/1e9,capture_end_monotonic=capture_end/1e9,
            capture_offset_into_measurement_seconds=capture_begin/1e9-begin,request_monotonic=request['at']),
        profile_reader_source_sha256={str(path):sha(path) for path in (
            ROOT/'benchmarks/training_perf/inference_adk_qat_nsys_nodes.py',
            ROOT/'benchmarks/training_perf/inference_adk_qat_profile_readout.py')},
        limitation='Current-best node-trace diagnostic with original full-window/captured work validity, zero campaign preemptions/context/task failures and all native/source/hardware/seed/FD guards. Node timing includes profiling overhead; no API-correlation CPU gap, target/draft phase, unprofiled speedup,600s/alltenwindows,uniformfull32K or quality promotion.')
    write(prep/'closed_diagnostic_v608.json', result)
    runpy.run_path(str(BASE/'preparation/retain_and_audit_v608_gpu.py'), run_name='__main__')
    print(json.dumps(dict(version=version, metrics=result['metrics'], host=host,
        policy_headers=len(policies), source_pins=result['source_pins_verified'],
        hardware_artifacts=len(hardware), native_MTP_exercised=native_speculation['all_six_ranks_exercised']),indent=2))
    return result


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_AS,(4*2**30,4*2**30))
    result = audit_run()
    audit = SimpleNamespace(RUN=Path(result['run']), RECORD=BASE/'runs_native_MTP2_graphnode_nsys5_fd_v608'/Path(result['run']).name)
