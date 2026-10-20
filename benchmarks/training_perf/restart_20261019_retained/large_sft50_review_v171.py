"""Close the exact33-cache pilot and failed common600; retain the guarded successor."""
from datetime import datetime,timezone
import hashlib,json
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015';Q=A.parent/'gpu_queue/jobs'
def read(path):return json.loads(Path(path).read_text())
def ref(path):
    path=Path(path)
    with path.open('rb') as file:digest=hashlib.file_digest(file,'sha256').hexdigest()
    return dict(path=str(path),sha256=digest)
failed_preparation=A/'research_sources'/Path(__file__).name
archive=A/'research_sources'/(Path(__file__).stem+'_revision2.py')
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
pilot_path=A/'cache33_readout_v1.json';pilot=read(pilot_path);old=read(A/'decode_reuse_readout_v1.json')
assert pilot['passed'] and pilot['all18_owned_gradient_words_exact'] and pilot['all880_endpoint_words_exact']
assert pilot['total_cache_sites']==33 and pilot['additional_cache_scopes_checked']==36 and pilot['measured_loop_MFU_percent']>50
short=Q/'large-sft50-cache33-model-20261020-v1';short_receipt=read(short/'receipt.json');assert short_receipt['exit_code']==0
reader=Q/'large-sft50-cache33-reader-20261020-v1';assert read(reader/'receipt.json')['exit_code']==0
traffic_path=A/'GPU0_cache_traffic_readout_v1.json';traffic=read(traffic_path)
assert traffic['all16_packet_annotations_verified'] and not traffic['causal_cache_gain_proven'] and not traffic['whole_update_activity_budget_claimed']
failed=Q/'large-sft50-cache33-isolatedCPU-sustained-seed7-20261020-v1'
receipt=read(failed/'receipt.json');summary=read(failed/'worker/summary.json');inner=read(failed/'worker/launch.json');outer=read(failed/'launch.json')
assert receipt['exit_code']==1 and not receipt['timed_out'] and not summary['passed']
assert summary['error']=='AssertionError: Counter collector exited early'
assert inner['trainer_CPUs']==list(range(22))+[24,25] and inner['collector_CPUs']==[22,23]
captures={rank:[json.loads(line) for line in (failed/f'worker/pm/gpu{rank}/capture.jsonl').read_text().splitlines()] for rank in range(6)}
unexpected=[row for row in captures[0] if row.get('type')=='unexpected_owner'];assert len(unexpected)==1
assert unexpected[0]['pid']==7872 and unexpected[0]['owner_type']=='G'
errors=[row for row in captures[0] if row.get('type')=='error'];assert errors and errors[0]['capture_valid'] is False
rank_results=[];pids={outer['pid'],inner['pid'],inner['controller_pid'],271976}
for rank in range(6):
    path=failed/f'worker/rank{rank}.result.json';result=read(path);boot=read(failed/f'worker/rank{rank}.boot.json');pids.add(boot['pid'])
    assert result.get('error') is None and len(result['rows'])==1
    rank_results.append(dict(rank=rank,result=ref(path),warmup_rows=1,measured_updates_completed=0))
    resource=next(row for row in captures[rank] if row.get('type')=='resources')
    pids.update(thread['tid'] for thread in resource['threads'])
PID_audit=[dict(pid=pid,exists=Path(f'/proc/{pid}').exists()) for pid in sorted(pids)]
assert not any(row['exists'] for row in PID_audit),'Inspect retained failed-job processes before closure'
assert read(A/'cache33_sustained_seed7_watcher_v1.json')['reader_exit_code'] is None
future='large-sft50-cache33-isolatedCPU-sustained-seed7-20261020-v2';assert not (Q/future).exists()
tests={name:ref(A/name) for name in ('cache33_CPU_v1.log','cache33_long_CPU_v1.log','cache33_sustained_CPU_v1.log',
    'cache33_quality_CPU_v2.log','cache33_quality_CPU_v3.log','cache33_service_window_CPU_v3.log')}
for name,count in (('cache33_quality_CPU_v2.log',5),('cache33_quality_CPU_v3.log',3),('cache33_service_window_CPU_v3.log',2)):
    assert f'{count} passed' in (A/name).read_text()
proposal_path=A/'GPU6_backend_isolation_proposal_v1.json';proposal=read(proposal_path)
assert not proposal['executed'] and not proposal['application_changes_made'] and proposal['target']['SwarmUI_backend_id']==10
report=dict(schema='large_sft_first_principles_review_v171',utc=datetime.now(timezone.utc).isoformat(),source=ref(archive),
    previous=ref(A/'first_principles_review_v170.json'),retained_preparation_failure=dict(source=ref(failed_preparation),
        error="KeyError:error; successful rank JSON omits error. No evidence overwritten; revision2 uses get()."),
    goal_status='active',current_goal_turn_classification='progress',
    sampled_copy_analysis=dict(readout=ref(traffic_path),closure=ref(A/'GPU0_cache_traffic_closure_v1.json'),
        seconds=traffic['seconds'],CPU_seconds=traffic['CPU_seconds'],peak_RSS_bytes=traffic['peak_RSS_bytes'],
        read_owner_groups=len(traffic['read_owners']),all_selected_copy_records=traffic['all_selected_copy_records'],
        all16_packet_annotations_verified=True,whole_update_budget_or_causal_saving_claimed=False,
        scope='Actual CUDA-correlation/CPU-owner attribution, including delayed copies. Copy durations overlap; neither sampled transfer bytes nor logical cache byte counts establish recoverable update time.'),
    new_best_observed_short=dict(readout=ref(pilot_path),GPU_receipt=ref(short/'receipt.json'),CPU_reader_receipt=ref(reader/'receipt.json'),
        measured_loop_MFU_percent=pilot['measured_loop_MFU_percent'],measured_two_update_seconds=pilot['measured_loop_seconds'],
        mean_complete_update_seconds=pilot['mean_complete_update_seconds'],whole_queue_seconds=short_receipt['wall_seconds'],
        peak_trainer_rss_GiB=pilot['peak_trainer_rss_GiB'],all18_gradient_and880_endpoint_words_exact=True,
        total_cache_sites=33,additional_cache_scopes_checked=36,additional_local_layers=dict(GPU4=46,GPU5=52),
        measured_MFU_point_delta_from31=pilot['measured_loop_MFU_percent']-old['measured_loop_MFU_percent'],
        two_update_seconds_saved_from31=old['measured_loop_seconds']-pilot['measured_loop_seconds'],
        whole_queue_seconds_delta_from31=short_receipt['wall_seconds']-old['whole_queue_job_seconds'],
        causal_cache_speedup_proven=False,whole_job_improvement_claimed=False,
        original_caps_and_GPU2_row_release_ten_weights_only_lookahead_preserved=True,
        short_native_endpoint_quality_reusable_by_exact_words=True,longer_quality_qualified=False),
    isolated_CPU_common600_failure=dict(receipt=ref(failed/'receipt.json'),summary=ref(failed/'worker/summary.json'),
        launch=ref(failed/'worker/launch.json'),cleanup=ref(failed/'worker/controller_rank_cleanup.json'),
        counter_capture=ref(failed/'worker/pm/gpu0/capture.jsonl'),first_local_unexpected_owner=unexpected[0],counter_errors=errors,
        whole_queue_seconds=receipt['wall_seconds'],controller_seconds=summary['seconds'],peak_trainer_rss_bytes=summary['peak_trainer_rss_bytes'],
        trainer_CPUs=inner['trainer_CPUs'],collector_CPUs=inner['collector_CPUs'],ranks=rank_results,owned_PID_audit=PID_audit,
        all_owned_processes_absent=True,queue_completion_status=read('/tmp/large_sft_cache33_queue_completion_status.txt'),
        measured_updates_completed=0,common600_complete=False,endpoint_exported=False,CPU_reader_enqueued=False,
        collector_CPU_speedup_proven=False,partial_MFU_claimed=False,
        decision='Same GPU6 ComfyUI PID7872 created an unexpected GPU0 graphics context as in the previous async600 failure. Strict device attribution guard rejected it. CPU isolation and33cache initialized and warmed, but no measured update completed; no sustained throughput conclusion. Keep the owner guard and all counter limits. Do not repeat while this backend is active.'),
    narrow_service_window=dict(proposal=ref(proposal_path),user_approval='pending',application_changes_made=False,signals_sent=False,
        repository_instruction='Physical GPU6 and unrelated services are excluded.',
        proposed_action='After the active workflow finishes, temporarily disable only SwarmUI backend10 through its managed API; restore it after one bounded600 attempt. Never stop the shared systemd unit. Independent restoration watchdog must be prepared before any disable.',
        guarded_runner=ref(H/'large_sft_fresh_cache33_service_isolated_run.py'),window_guard=ref(H/'large_sft_GPU6_backend_window.py'),
        guarded_preparer=ref(Path(__file__).with_name('large_sft50_prepare_cache33_sustained_seed7_v2.py')),
        next_job=future,next_job_enqueued=False,all_original_performance_numerical_owner_counter_and_memory_gates_preserved=True),
    matched_longer_quality_prepared=dict(reader=ref(H/'large_sft_fresh_cache33_long_retained_quality_readout.py'),
        source=ref(Path(__file__).with_name('large_sft50_cache33_quality_source.py')),candidate_job=future,
        actual_native_updates_must_match=True,original_native_and_heldout_scorer_and_bootstrap_gates_unchanged=True,
        native_worker_seconds=3300,scorer_worker_seconds=600,host_GiB=64,jobs_enqueued=False),
    CPU_tests=tests,remaining=['Obtain the narrow service window; run one original common600/all10windows/counter/board-energy qualification.',
        'Match actual longer endpoints to original native and held-out quality across seeds7/11; retain failed trajectories as diagnostics.',
        'Finish global fixed-FP64 qualification audit and whole-job time/energy to equivalent quality.'],
    full_frozen_model_exports_created=False,goal_completed=False,MFU_qualified=False,training_quality_qualified=False)
output=A/'first_principles_review_v171.json'
with output.open('x') as file:file.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(json.dumps(dict(review=ref(output),best_observed_short_MFU_percent=pilot['measured_loop_MFU_percent'],owned_processes_absent=True,service_approval='pending',goal_status='active')))
