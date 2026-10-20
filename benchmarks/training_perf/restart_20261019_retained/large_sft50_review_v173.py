"""Close valid49.48percent common600 and quantify the remaining critical gap."""
from datetime import datetime,timezone
import collections,hashlib,json,statistics
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015';Q=A.parent/'gpu_queue/jobs'
def read(path):return json.loads(Path(path).read_text())
def ref(path):
    path=Path(path)
    with path.open('rb') as file:digest=hashlib.file_digest(file,'sha256').hexdigest()
    return dict(path=str(path),sha256=digest)
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
label='large-sft50-cache33-isolatedCPU-sustained-seed7-20261020-v4';D=Q/label;S=Q/'large-sft50-cache33-model-20261020-v1'
proof_path=A/'cache33_sustained_seed7_readout_v4.json';proof=read(proof_path);measurement=proof['measurement']
assert proof['passed'] and proof['updates']==12 and proof['seed']==7 and proof['total_cache_sites']==33
assert proof['actual_GPU_execution_source_and_all_update_diagnostics_verified'] and proof['all_current_storage_lifetimes_closed']
assert measurement['all_ten_minute_windows_reported'] and measurement['same_window_counters_and_energy_complete']
assert not measurement['conservative_measured_MFU_above50']
receipt=read(D/'receipt.json');summary=read(D/'worker/summary.json');assert receipt['exit_code']==0 and summary['passed']
assert summary['collector_exit_codes']==dict.fromkeys(map(str,range(6)),0)
phase_rows=[];early_adapter_checks=[];PID_audit=[]
for rank in range(6):
    comparisons={};records={}
    for arm,directory in (('short',S),('sustained',D)):
        path=directory/f'worker/rank{rank}.result.json';result=read(path);records[arm]=result;rows=[]
        for profile in result['stage_service_profiles']:
            if profile['repetition']==0:continue
            gpu=collections.defaultdict(float);cpu=collections.defaultdict(float)
            for sample in profile['samples']:
                gpu[sample['phase']]+=sample['CUDA_stream_span_seconds']
                cpu[sample['phase']]+=sample['CPU_stop_monotonic_seconds']-sample['CPU_start_monotonic_seconds']
            rows.append(dict(repetition=profile['repetition'],GPU=dict(gpu),CPU=dict(cpu),GPU_sum=sum(gpu.values()),CPU_sum=sum(cpu.values())))
        comparisons[arm]=dict(result=ref(path),mean_GPU={phase:statistics.mean(row['GPU'].get(phase,0) for row in rows) for phase in ('reset','forward','head','backward')},
            mean_GPU_sum=statistics.mean(row['GPU_sum'] for row in rows),mean_CPU_sum=statistics.mean(row['CPU_sum'] for row in rows),per_update=rows)
    phase_rows.append(dict(rank=rank,**comparisons,GPU_span_increase=comparisons['sustained']['mean_GPU_sum']-comparisons['short']['mean_GPU_sum']))
    early_adapter_checks.extend(dict(rank=rank,repetition=rep,actual_adapter_digest_exact=records['short']['optimizer_update_evidence'][rep]['after_sha256']==records['sustained']['optimizer_update_evidence'][rep]['after_sha256']) for rep in range(3))
    pid=read(D/f'worker/rank{rank}.boot.json')['pid'];PID_audit.append(dict(pid=pid,absent=not Path(f'/proc/{pid}').exists()))
assert all(row['absent'] for row in PID_audit)
restoration=[json.loads(line) for line in (A/'cache33_backend10_restoration_v4.jsonl').read_text().splitlines()]
assert restoration[-1]['event']=='restored' and restoration[-1]['backend_id']==10 and restoration[-1]['port7006_listening']
quality=read(A/'cache33_quality_chain_seed7_terminal_v1.json');assert not quality['native_control_started'] and not quality['candidate_evaluation_started']
assert (A/'cache33_quality_energy_not_admitted_v1.json').exists()
topology={}
for cpu in {*range(26),31}:
    root=Path(f'/sys/devices/system/cpu/cpu{cpu}')
    topology[str(cpu)]={name:(root/'topology'/name).read_text().strip() for name in ('physical_package_id','core_id','thread_siblings_list')}
    topology[str(cpu)]['L3_shared_cpu_list']=(root/'cache/index3/shared_cpu_list').read_text().strip()
rank_CPUs=[[0,1,2],[3,4,5],[6,8,9],[12,13,14],[15,16,17],[18,19,20]]
physical=lambda cpu:(topology[str(cpu)]['physical_package_id'],topology[str(cpu)]['core_id'])
assert len({physical(cpu) for group in rank_CPUs for cpu in group})==18
assert physical(31) not in {physical(cpu) for group in rank_CPUs for cpu in group}
assert all(len({topology[str(cpu)]['L3_shared_cpu_list'] for cpu in group})==1 for group in rank_CPUs)
target_seconds=100*proof['useful_FLOPs_per_update']/(50*proof['unchanged_hardware_BF16_TFLOPs']*1e12)
windows=measurement['useful_work']['windows'];energy=measurement['energy600']
counter_summary=[dict(rank=row['gpu'],integrity_passed=row['integrity_passed'],minute0=row['windows'][0]) for row in measurement['counters']]
report=dict(schema='large_sft_first_principles_review_v173',utc=datetime.now(timezone.utc).isoformat(),source=ref(archive),previous=ref(A/'first_principles_review_v172.json'),
    current_goal_turn_classification='progress',goal_status='active',readout=ref(proof_path),GPU_receipt=ref(D/'receipt.json'),
    CPU_reader_closure=ref(A/'cache33_sustained_seed7_reader_closure_v4.json'),queue_completion=ref(A/'cache33_sustained_seed7_completion_queue_v4.json'),
    valid_common600=True,common600_MFU_percent=measurement['useful_work']['interval']['MFU_percent'],
    all_ten_minute_MFU_percent=[row['MFU_percent'] for row in windows],loop_MFU_percent=proof['measured_loop_MFU_percent'],
    mean_complete_update_seconds=proof['mean_complete_update_seconds'],target50_seconds_per_update=target_seconds,
    mean_complete_update_gap_seconds=proof['mean_complete_update_seconds']-target_seconds,
    loop_time_per_update_gap_seconds=proof['measured_loop_seconds']/12-target_seconds,
    all12_actual_updates_and880_endpoint_tensors_closed=True,whole_queue_seconds=receipt['wall_seconds'],peak_trainer_RSS_GiB=proof['peak_trainer_rss_GiB'],
    common600_six_board_joules=[energy['joules_lower'],energy['joules_upper']],counter_summary=counter_summary,
    owned_rank_cleanup=PID_audit,service_restoration=ref(A/'cache33_backend10_restoration_v4.jsonl'),backend10_reenabled_and_listening_verified=True,
    native_quality_budget_not_spent=True,quality_chain_terminal=ref(A/'cache33_quality_chain_seed7_terminal_v1.json'),
    early_adapter_digest_checks=early_adapter_checks,all18_early_adapter_digests_exact=all(row['actual_adapter_digest_exact'] for row in early_adapter_checks),
    phase_comparison=phase_rows,phase_scope='CUDA stream spans include CPU enqueue gaps and waits. CPU spans are operation wall spans, not CPU busy time. Different boot/length/collector/affinity contexts prevent causal attribution from this comparison.',
    measured_findings=['GPU4 mean packet-phase spans increase0.8972s andGPU1 increases1.2151s versus the exact33cache short pilot; complete-update mean increases1.5464s.',
        'GPU4 first-minute DRAM is465.65–465.79GB/s and PCIe read/write.885/1.098GB/s. Window averages do not prove a hardware bandwidth ceiling or absence of burst stalls.',
        'The current recipe already has one gradient and one presence allreduce, not220gradient allreduces. Do not repeat the proposed bucket optimization.',
        'Six dedicated-core collectors consume27.37–31.34CPU seconds each; this does not identify GPU-driver interference. No causal profiling-overhead conclusion.'],
    research=dict(primary_sources=['https://docs.nvidia.com/cupti/main/main.html','https://docs.nvidia.com/cupti/api/group__CUPTI__PM__SAMPLING__API.html'],
        supported_fact='PM sampling interval/trigger and host decoding are configurable; profiling overhead is workload-dependent.',
        no_evidence_that_a_slower_sampling_or_decode_rate_will_fix_this_workload=True,
        PM20sampling_owner100ms_and_all_integrity_guards_unchanged=True),
    next_bounded_screen=dict(decision='Prepare a two-update exact-math pilot with three distinct physical cores per rank, within each measured L3 domain, avoiding CPU7/31 used by our CPU analysis. Preserve original26CPU queue reservation, all GPU caps, objective, diagnostics,33cache/v4decode/row/ten-weight/host-lookahead behavior. Record active per-thread affinity; compare all18gradient/880endpoint words. No causal gain or full600 admission before actual end-to-end result.',
        proposed_rank_CPUs=rank_CPUs,current_topology=topology,all18physical_cores_distinct=True,CPU31_physical_core_excluded=True,
        no_GPU6_or_service_change=True,enqueued=False,why='Current24logical trainer affinity includes SMT siblings24/25 of physical0/1, and CPU31 shares physical7. Per-rank physical/core-local placement is a bounded host-scheduling hypothesis addressing the observed CPU/stream-span increase without arithmetic changes.'),
    second_seed_fixed_update_foundation=dict(source=ref(H/'large_sft_fresh_cache33_quality_worker.py'),CPU_tests=ref(A/'cache33_quality_worker_CPU_v1.log'),launched=False),
    remaining=['Improve and verify actual sustained MFU above50 with all10windows/counters/energy retained.',
        'Matched longer original-native heldout quality across seeds7/11 and whole-job time/energy to equivalent quality.'],
    MFU_qualified=False,training_quality_qualified=False,goal_completed=False)
output=A/'first_principles_review_v173.json'
with output.open('x') as file:file.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(json.dumps(dict(review=ref(output),sustained_MFU_percent=report['common600_MFU_percent'],complete_update_gap_seconds=report['mean_complete_update_gap_seconds'],all18_early_adapter_digests_exact=report['all18_early_adapter_digests_exact'],goal_status='active')))
