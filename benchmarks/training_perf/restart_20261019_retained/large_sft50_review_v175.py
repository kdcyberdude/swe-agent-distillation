"""Record observer rejection, actual allocator failure and current critical path."""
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
baseline=read(A/'cache33_readout_v1.json');poll_path=A/'cache33_poll10_readout_v1.json';poll=read(poll_path)
assert poll['passed'] and poll['all18_owned_gradient_words_exact'] and poll['all880_endpoint_words_exact'] and poll['all6_actual10ms_observer_bindings_verified']
assert poll['measured_loop_MFU_percent']<baseline['measured_loop_MFU_percent']
failure=Q/'large-sft50-cache33-more5090-model-20261020-v1';receipt=read(failure/'receipt.json');assert receipt['exit_code']==1
results=[read(failure/f'worker/rank{rank}.result.json') for rank in range(6)]
assert results[1]['error'].startswith('OutOfMemoryError:') and all(not result['complete'] for result in results)
alive=[]
for rank in range(6):
    boot=read(failure/f'worker/rank{rank}.boot.json');pid=boot['pid'];alive.append(Path(f'/proc/{pid}').exists())
assert not any(alive)
graph=Q/'large-sft50-current-critical-path-CPU-20261020-v2';graph_receipt=read(graph/'receipt.json');graph_path=graph/'worker/result.json';graph_report=read(graph_path)
assert graph_receipt['exit_code']==0 and graph_report['passed'] and graph_report['updates']==12 and graph_report['packet_spans_checked']==27648
records=graph_report['records'];sensitivity=[]
for index,case in enumerate(records[0]['scenarios']):
    sensitivity.append(dict(physical_GPUs=case['physical_GPUs'],artificial_backward_service_reduction_seconds_per_card=.5,
        mean_conditional_graph_reduction_seconds=statistics.mean(row['scenarios'][index]['conditional_reduction_seconds'] for row in records)))
profile=Q/'large-sft50-GPU4-packet-profile-model-20261020-v1';profile_path=A/'GPU4_packet_profile_readout_v1.json'
profile_receipt=read(profile/'receipt.json') if (profile/'receipt.json').exists() else None
profile_report=read(profile_path) if profile_path.exists() else None
analysis_path=A/'GPU4_packet_trace_analysis_v1.json';analysis=read(analysis_path) if analysis_path.exists() else None
if profile_report:
    assert profile_receipt['exit_code']==0 and profile_report['passed'] and profile_report['all18_owned_gradient_words_exact'] and profile_report['all880_endpoint_words_exact']
    assert profile_report['instrumented_kernel_trace_closed'] and profile_report['profile_excluded_from_performance_promotion']
if analysis:assert profile_report and analysis['all16_packet_annotations_and_correlated_CUDA_kernels_verified'] and analysis['physical_gpu']==4
report=dict(schema='large_sft_first_principles_review_v175',utc=datetime.now(timezone.utc).isoformat(),source=ref(archive),previous=ref(A/'first_principles_review_v174.json'),
    goal_status='active',current_goal_turn_classification='progress',valid_sustained_control_MFU_percent=49.47919167902665,
    observer_screen=dict(readout=ref(poll_path),GPU_receipt=ref(Q/'large-sft50-cache33-poll10-model-20261020-v1/receipt.json'),reader_closure=ref(A/'cache33_poll10_reader_closure_v1.json'),
        all18_gradient_words_and880_endpoint_words_exact=True,all6_actual10ms_bindings_verified=True,
        actual_short_MFU_percent=poll['measured_loop_MFU_percent'],control_short_MFU_percent=baseline['measured_loop_MFU_percent'],
        two_update_seconds=poll['measured_loop_seconds'],complete_update_seconds=poll['complete_update_seconds'],whole_queue_job_seconds=poll['whole_queue_job_seconds'],
        sustained_promotion_admitted=False,decision='50.45446percent is below50.95913percent control; no gain established. Do not spend600 on this observer cadence.'),
    extra5090_storage_failure=dict(receipt=ref(failure/'receipt.json'),cost=ref(A/'cache33_more5090_cost_review_v1.json'),memory_review=ref(A/'cache33_more5090_memory_review_v1.json'),
        rank1_result=ref(failure/'worker/rank1.result.json'),allocator_snapshot=ref(failure/'worker/rank1.allocator_snapshot.json'),torchrun_log=ref(failure/'worker/torchrun.log'),
        wall_seconds=receipt['wall_seconds'],local_rank1_error=results[1]['error'],all6_owned_rank_PIDs_dead=True,completed_updates=0,
        numerical_or_performance_or_quality_admitted=False,
        decision='Ten exact frozen matrices onGPU1 andGPU5 passed conditional requested-byte estimates butGPU1 hit original quota on126MiB persistent-PDS allocation before completed warmup. Other ranks report peer connection closure; torchrun first-observed process is not independent evidence of six numerical failures. Original caps remain unchanged. Original failed sources are retained in queue snapshots and separate research_sources copies. Conditional live bytes do not qualify reservation/fragmentation. No unchanged retry.'),
    current_packet_dependency_replay=dict(readout=ref(graph_path),receipt=ref(graph/'receipt.json'),wall_seconds=graph_receipt['wall_seconds'],
        all12_updates_and27648_packet_spans_verified=True,
        mean_conditional_path_seconds_by_physical_GPU={str(rank):statistics.mean(row['conditional_path_seconds_by_physical_GPU'][str(rank)] for row in records) for rank in range(6)},
        artificial_service_sensitivity=sensitivity,
        preparation_failure=ref(Q/'large-sft50-current-critical-path-CPU-20261020-v1/receipt.json'),
        CPU_only_repair='v1 completed calculations but failed to create output parent; v2 creates it and reruns CPU only. Failed manifest/log/source bytes remain in v1 queue snapshot.',
        hardware_limit_or_measured_speedup_claimed=False,
        decision='Mean compute-path contribution is28.7044sGPU4 and15.2247sGPU1. Artificial.5s backward reduction on eachGPU1+5 saves only.1415s conditional graph time. Cancel the proposed smaller-cache pilot and inspect actual GPU4 kernel/copy/API samples. The graph omits transfer/head/reset/optimizer and real packet costs include waits; it is a sensitivity ranking, not a hardware bound.'),
    current_GPU4_profile=dict(source=ref(H/'large_sft_fresh_GPU4_packet_profile.py'),reader=ref(H/'large_sft_fresh_GPU4_packet_profile_readout.py'),
        preparer=ref(H/'restart_20261019_retained/large_sft50_prepare_GPU4_packet_profile_v1.py'),CPU_regressions=ref(A/'GPU4_packet_profile_CPU_v1.log'),
        queued=True,launch=ref(profile/'launch.json') if (profile/'launch.json').exists() else None,
        receipt=ref(profile/'receipt.json') if profile_receipt else None,readout=ref(profile_path) if profile_report else None,
        original18_gradient_and880_endpoint_words_verified=bool(profile_report),policy=dict(rank=4,repetition=1,document=2,phases=['forward','backward'],starts=list(range(24576,32768,1024))),
        worker_seconds=720,controller_seconds=780,queue_seconds=810,trainer_host_GiB=164,queue_host_GiB=176,
        original33_activation_caches_GPU2_storage_arithmetic_objective_and_all_caps_preserved=True,
        GPU6_or_application_changes=False,new_frozen_model_exports=False,performance_promotion_allowed=False,
        decision='One joined16-packet CPU/CUDA diagnostic on currentGPU4; exact state closure before CPU correlation analysis. Shapes/stacks/memory/FLOP recording disabled. CPU4 lifecycle/selection/recipe/deepreader regressions passed. Actual runtime trace, not a new throughput candidate.'),
    CPU_trace_analysis=dict(source=ref(H/'large_sft_fresh_GPU4_packet_trace_analysis.py'),CPU_tests=ref(A/'GPU4_packet_trace_CPU_v1.log'),
        watcher=ref(H/'restart_20261019_retained/large_sft50_watch_GPU4_packet_trace_v1.py'),readout=ref(analysis_path) if analysis else None,
        complete=bool(analysis),all16_launch_correlated_samples_verified=bool(analysis),
        next='Inspect actualGPU4 kernel family/owner costs and copy/API intervals; derive scope-correct conditional saving before choosing next arithmetic or storage proof. Collection gaps are not idle time.'),
    GPU4_sample_findings=dict(trace_kernel_records=analysis['trace_kernel_records'] if analysis else None,
        backward_kernel_families=analysis['phase_kernel_sums']['backward'][:12] if analysis else [],
        critical_scope='Sixteen lateDoc2joined packet samples only. BF16 attentionGEMMs, selectedVJP and PDS dominate sampled backward kernel sums. 480FP32add kernels sum.085010487s and240PDS kernels sum.181109091s. Counts are compatible with two pending-bank adds per global query/KV call, but neither sample sums nor conditional graph slopes prove an end-to-end saving.',
        decision='Use the maintained pendingKVepilogue as an actual-input operation hypothesis: fuse a single-BF16 product into its FP32 destination while retainingquery256 order. Rounding/GEMM selection can differ, so require both-arm fixedFP64/zero/outlier checks and balanced same-card backward timing before any model admission.'),
    next_operation=dict(source=ref(H/'large_sft_fresh_GPU4_pending_KV_probe.py'),
        preparer=ref(H/'restart_20261019_retained/large_sft50_prepare_GPU4_pending_KV_v1.py'),CPU_tests=ref(A/'GPU4_pending_KV_CPU_v1.log'),
        job_label='large-sft50-GPU4-pending-KV-20261020-v1',worker_seconds=240,queue_seconds=270,GPU4_GiB=10,host_GiB=16,CPU_threads=2,
        only_GPU4_operation_with_all0through5_reserved_for_cost_isolation=True,GPU6_or_service_changes=False,
        source_current_global47_Doc2_lineage_required=True,both_native_and_candidate_fixed_FP64_groups0_and3_required=True,
        full_forward_statistics_words_zero_and_significant_outlier_checks_required=True,
        minimum_each_pair_backward_speedup=1.10,minimum_each_pair_projected12_document_GPU4_saving_seconds=1.25,
        actual_model_or_MFU_or_quality_admitted=False),
    remaining=['Actual above50MFU sustained600 with all10windows and matched DRAM/PCIe/energy.',
        'Matched longer native heldout quality across seeds7/11 and whole-job time/energy to equivalent quality.'],
    MFU_qualified=False,training_quality_qualified=False,goal_completed=False)
output=A/'first_principles_review_v175.json'
with output.open('x') as file:file.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(json.dumps(dict(review=ref(output),observer_promotion=False,extra5090_memory_fit=False,smaller_cache_retry_admitted=False,
    actual_GPU4_trace_complete=bool(profile_report),CPU_trace_analysis_complete=bool(analysis),goal_status='active')))
