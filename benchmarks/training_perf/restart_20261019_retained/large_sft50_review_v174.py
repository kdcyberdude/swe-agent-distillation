"""Reject unhelpful rank placement; close conservative-observer sensitivity."""
from datetime import datetime,timezone
import hashlib,json,statistics
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015';Q=A.parent/'gpu_queue/jobs'
def read(path):return json.loads(Path(path).read_text())
def ref(path):
    path=Path(path)
    with path.open('rb') as file:digest=hashlib.file_digest(file,'sha256').hexdigest()
    return dict(path=str(path),sha256=digest)
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
rank_path=A/'cache33_rankCPU_readout_v1.json';rank=read(rank_path);baseline=read(A/'cache33_readout_v1.json')
assert rank['passed'] and rank['all18_owned_gradient_words_exact'] and rank['all880_endpoint_words_exact']
assert len(rank['rank_CPU_checks'])==6 and all(row['all_three_actual_update_thread_masks_verified'] for row in rank['rank_CPU_checks'])
rank_job=Q/'large-sft50-cache33-rankCPU-model-20261020-v1';assert read(rank_job/'receipt.json')['exit_code']==0
analysis=Q/'large-sft50-completion-poll-sensitivity-CPU-20261020-v2';analysis_receipt=read(analysis/'receipt.json')
evidence_path=A/'completion_poll_sensitivity_readout_v1.json';evidence=read(evidence_path)
assert analysis_receipt['exit_code']==0 and evidence['passed'] and evidence['original_interval_and_all10windows_reproduced_exactly']
assert evidence['all_delayed_bounds_monotonically_reduce_or_preserve_credited_work']
assert all(row['common600_MFU_percent']==49.47919167902665 for row in evidence['sensitivity'])
failed_label='large-sft50-completion-poll-sensitivity-CPU-20261020-v1';assert not (Q/failed_label).exists()
sustained=Q/'large-sft50-cache33-isolatedCPU-sustained-seed7-20261020-v4'
results=[read(sustained/f'worker/rank{r}.result.json') for r in range(6)];tails=[]
for repetition in range(1,13):
    lower=[];upper=[];stops=[]
    for result in results:
        samples=[row for row in result['packet_completion']['packet_samples'] if row['repetition']==repetition]
        lower.extend(row['enqueue_before_monotonic_seconds'] for row in samples)
        upper.extend(row['completion_observed_monotonic_seconds'] for row in samples)
        stops.append(result['rows'][repetition]['stop_monotonic_seconds'])
    tails.append(dict(repetition=repetition,post_native_tail_lower_seconds=max(0,min(stops)-max(upper)),
        post_native_tail_upper_seconds=max(stops)-max(lower)))
lower_mean=statistics.mean(row['post_native_tail_lower_seconds'] for row in tails);upper_mean=statistics.mean(row['post_native_tail_upper_seconds'] for row in tails)
gap=read(A/'first_principles_review_v173.json')['mean_complete_update_gap_seconds'];assert upper_mean<gap
label='large-sft50-cache33-poll10-model-20261020-v1';directory=Q/label;processes=[]
for path in Path('/proc').iterdir():
    if not path.name.isdigit():continue
    try:
        if any(arg.endswith(b'large_sft50_prepare_cache33_poll10_v1.py') for arg in (path/'cmdline').read_bytes().split(b'\0')):
            processes.append(dict(PID=int(path.name),command_matches=True))
    except (FileNotFoundError,ProcessLookupError,PermissionError):pass
assert processes or (directory/'job.json').exists(),'Inspect actual preparer before recording a wait'
report=dict(schema='large_sft_first_principles_review_v174',utc=datetime.now(timezone.utc).isoformat(),source=ref(archive),previous=ref(A/'first_principles_review_v173.json'),
    goal_status='active',current_goal_turn_classification='progress',valid_sustained_control_MFU_percent=49.47919167902665,
    rank_CPU_screen=dict(readout=ref(rank_path),receipt=ref(rank_job/'receipt.json'),reader_closure=ref(A/'cache33_rankCPU_reader_closure_v1.json'),
        all18_gradient_and880_endpoint_words_exact=True,all6_actual_rank_thread_masks_verified=True,
        observed_short_MFU_percent=rank['measured_loop_MFU_percent'],control_short_MFU_percent=baseline['measured_loop_MFU_percent'],
        two_update_seconds=rank['measured_loop_seconds'],control_two_update_seconds=baseline['measured_loop_seconds'],
        whole_queue_seconds=rank['whole_queue_job_seconds'],control_whole_queue_seconds=baseline['whole_queue_job_seconds'],
        peak_trainer_RSS_GiB=rank['peak_trainer_rss_GiB'],training_throughput_improvement_observed=False,
        causal_startup_speedup_proven=False,sustained_promotion_admitted=False,
        decision='Physical/L3-local placement is numerically/lifecycle valid but50.87309percent is slightly below50.95913control. Do not spend another600 on this no-gain screen; preserve it as an unpromoted placement alternative. Whole-job324.49s vs345.22s has unmatched initialization/boot contexts and is not attributed causally.'),
    completion_sensitivity=dict(readout=ref(evidence_path),closure=ref(A/'completion_poll_sensitivity_closure_v1.json'),receipt=ref(analysis/'receipt.json'),
        queue_seconds=analysis_receipt['wall_seconds'],analysis_seconds=evidence['seconds'],CPU_seconds=evidence['CPU_seconds'],peak_RSS_bytes=evidence['peak_RSS_bytes'],
        original600_and_all10_windows_reproduced=True,sensitivity=evidence['sensitivity'],
        original_trace_window_seconds=evidence['trace_runtime_window_seconds'],EventQuery_count_and_duration_us=evidence['runtime_API_counts_and_duration_us']['cudaEventQuery'],
        query_thread_attribution_proven=False,causal_speedup_or_whole_job_query_budget_proven=False,
        preparation_failure=dict(source=ref(H/'restart_20261019_retained/large_sft50_prepare_completion_poll_sensitivity_v1.py'),job_enqueued=False,
            error='Queue source-locality restriction rejected real/alex trace path. v2 pins the same trace bytes through their project alias; original failed source/cost retained.'),
        decision='Additional1/5/10/20ms upper-observation delays never increase credited work; current600credit is unchanged and selected minute credits decrease. This supports conservative-resolution semantics, not predicted actual delay, thread attribution or attainable throughput.'),
    post_native_tail=dict(per_update=tails,mean_lower_seconds=lower_mean,mean_upper_seconds=upper_mean,complete_update_target_gap_seconds=gap,
        scope='Bounds between completion of the last native decoder/head operation on any rank and the original synchronized update endpoint. Includes all reduction/finite/norm/clip/Adam/barrier/diagnostic work; it does not isolate a function cost.',
        decision='Average upper.461s is smaller than required.542s complete-update gap. Eliminating post-native work alone cannot close the mean gap on this retained timing. Current route transports per-document BF16 values and native gradient reduction is already bucketed; no new reduction arithmetic or owner-local rewrite admitted.'),
    observer_prototype=dict(source=ref(H/'large_sft_completion_poll10.py'),CPU_tests=ref(A/'completion_poll10_CPU_v1.log'),
        same_original_observe_bytecode=True,original_submit_finish_device_queue_error_semantics_retained=True,
        original_sleep_seconds=.001,new_measurement_only_sleep_seconds=.010,inter_GPU_progress_or_PM_or_owner_polling_changed=False),
    next_bounded_model=dict(job_label=label,preparer_processes=processes,queue_entry_present=(directory/'job.json').exists(),launch_present=(directory/'launch.json').exists(),
        source=ref(H/'large_sft_fresh_cache33_poll10_model.py'),reader=ref(H/'large_sft_fresh_cache33_poll10_readout.py'),
        preparer=ref(H/'restart_20261019_retained/large_sft50_prepare_cache33_poll10_v1.py'),CPU_tests=ref(A/'cache33_poll10_CPU_v1.log'),
        worker_seconds=720,controller_seconds=780,queue_seconds=810,trainer_host_GiB=164,queue_host_GiB=176,
        original18_gradient_and880_endpoint_checks_required=True,CPU_placement_reverted_to_original_control=True,
        empirical_short_screen_target_MFU_percent=51.5,short_target_guarantees_sustained50=False,service_changes=False,
        decision='One original two-update pilot tests only measurement-thread event-query backoff. Every event is still queried successfully before its upper timestamp; same arithmetic and objective. Use actual conservative bounds. Do not promote on CPU replay or prototype checks alone; original actual600/counters/energy and longer native quality remain required.'),
    remaining=['End-to-end speed screen and exact state closure for observer cadence.',
        'Actual sustained above50MFU with all10windows/same-windowDRAM-PCIe/board energy.',
        'Matched longer original-native heldout quality across seeds7/11; whole-job time/energy to equivalent quality.'],
    MFU_qualified=False,training_quality_qualified=False,goal_completed=False)
output=A/'first_principles_review_v174.json'
with output.open('x') as file:file.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(json.dumps(dict(review=ref(output),rank_CPU_gain_observed=False,conservative_delay_replay_passed=True,observer_model_enqueued=report['next_bounded_model']['queue_entry_present'],goal_status='active')))
