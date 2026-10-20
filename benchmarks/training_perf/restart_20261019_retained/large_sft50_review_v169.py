"""Close failed profiler cleanup, preserve its intact data and choose forward research."""
from datetime import datetime,timezone
import hashlib,json
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
D=A.parent/'gpu_queue/jobs/large-sft50-GPU0-packet-profile-20261020-v2'
def read(path):return json.loads(Path(path).read_text())
def ref(path):
    path=Path(path)
    with path.open('rb') as file:digest=hashlib.file_digest(file,'sha256').hexdigest()
    return dict(path=str(path),sha256=digest)
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
salvage_path=A/'GPU0_failed_profile_operation_salvage_v1.json';salvage=read(salvage_path)
assert salvage['admitted_for_operation_FP64_screen'] and salvage['all18_owned_gradient_words_exact']
assert not salvage['source_run_complete'] and not salvage['model_admitted'] and not salvage['endpoint_exported']
receipt=read(D/'receipt.json');assert receipt['exit_code']==1 and not receipt['timed_out']
red=A/'GPU0_observer_close_CPU_v1.log';green=A/'GPU0_observer_close_CPU_v2.log'
assert '2 failed, 1 deselected in 0.41s' in red.read_text() and '8 passed in 1.66s' in green.read_text()
analysis=salvage['packet_trace_analysis'];full_VJP=[row for row in analysis['owner_records'] if row['operation']=='VJP' and row['rows']==1024]
forward=analysis['phase_kernel_sums']['forward'];marlin=sum(row['summed_seconds'] for row in forward if 'marlin::Marlin<' in row['name'])
previous=read(A/'GPU0_VJP_readout_v1.json');assert not previous['passed'] and all(row['speedup']<1 for row in previous['tiles'])
report=dict(schema='large_sft_first_principles_review_v169',utc=datetime.now(timezone.utc).isoformat(),source=ref(archive),previous=ref(A/'first_principles_review_v168.json'),
    goal_status='active',current_goal_turn_classification='progress',
    failed_GPU_diagnostic=dict(job=ref(D/'job.json'),receipt=ref(D/'receipt.json'),summary=ref(D/'worker/summary.json'),
        whole_queue_seconds=receipt['wall_seconds'],first_local_failure='rank0originalcompletionobserver.finish:execution.timedisnottheownedhook',
        first_failure_traceback=salvage['failure_traceback'],all6workers_and_controller_dead_verified_in_CPU_salvage=True,
        all_three_updates_have_rows_on_all_ranks=True,final_async_diagnostics_joined=False,canonical_endpoint_exported=False,
        full_model_reader_or_training_qualification_passed=False,source_snapshots_verified=salvage['producer_snapshots_verified']),
    cleanup_fix=dict(source=ref(H/'large_sft_fresh_GPU0_packet_profile.py'),test=ref(H/'test_large_sft_fresh_GPU0_capture_lifecycle.py'),
        red=ref(red),green=ref(green),red_result='2failed0.41s',green_result='8passed1.66s',commit='8320d552f91',
        behavior='Restore the original timed completion-observer hook before delegating close. Keep wrapper ownership assertions; propagate genuine native cleanup failures. No original completion guard weakened. No GPU rerun for this repair.'),
    operation_salvage=dict(proof=ref(salvage_path),cost_review=ref(A/'GPU0_failed_profile_cost_review_v1.json'),
        queue_closure=ref(A/'GPU0_failed_profile_analysis_closure_v1.json'),CPU_tests=ref(A/'GPU0_failed_profile_CPU_v1.log'),
        actual_CPU_analysis_seconds=salvage['analysis_seconds'],actual_CPU_seconds=salvage['CPU_seconds'],peak_RSS_bytes=salvage['peak_RSS_bytes'],
        actual_finite_nonzero_BF16_inputs=26,all18_gradient_tensor_payloads_exact_to_best_control=True,
        last6_gradient_files_independently_checked_without_final_async_hash_receipts=True,all880_endpoint_words_exact=False,
        initial_adapter_SHA=salvage['initial_adapter_SHA'],checkpoint_scalar_SHA=salvage['checkpoint_scalar_SHA'],
        all16_actual_packet_annotations_and_launch_correlations_verified=True,trace=salvage['profile']['trace'],
        GPU_update_repeated=False,model_admitted=False,MFU_qualified=False,training_quality_qualified=False),
    first_principles=dict(forward_sample_native_Marlin_kernel_seconds=marlin,
        forward_sample_all_correlated_kernel_seconds=sum(row['summed_seconds'] for row in forward),
        native_full_packet_VJP_effective_TFLOPs_range=[min(row['sampled_effective_GEMM_TFLOPs_per_second'] for row in full_VJP),max(row['sampled_effective_GEMM_TFLOPs_per_second'] for row in full_VJP)],
        prior_5090_representative_VJP_cost_failure=ref(A/'GPU0_VJP_readout_v1.json'),repeat_unchanged_backward_tiles=False,
        interpretation='Sampled forward Marlin is a substantial kernel cost. This is not a whole-update causal budget: packet/kernel/owner sums overlap, collection gaps are intentional, profile joins alter scheduling and native GEMM sample rates are not model MFU. Earlier3replacement5090VJPtiles all slower on19GPU2representative operands; the new26actualGPU0operands do not by themselves justify rerunning the same kernels.'),
    next_operation=dict(cost_review=ref(A/'GPU0_Marlin_forward_cost_review_v1.json'),CPU_build_preflight=ref(A/'GPU0_Marlin_build_preflight_v1.json'),
        source=ref(H/'large_sft_fresh_GPU0_Marlin_forward_probe.py'),launcher=ref(H/'large_sft_fresh_GPU0_Marlin_launch.py'),
        CPU_tests=ref(A/'GPU0_Marlin_forward_CPU_v1.log'),
        primary_source='https://raw.githubusercontent.com/vllm-project/vllm/ced6857afa0ea7b2e3f0846a62e1394e90f15607/csrc/libtorch_stable/quantization/marlin/marlin.cu',
        reason='Pinned dispatcher selects first valid large tile, not a timing-selected optimum. Existing binary includes smaller native128-thread tiles. Test existing64row/oneCTA and48row/twoCTA launch families on actual layer20gate_up/down weights, seeded forward proxies and six natural tail sizes, after CPU compiled partition/guard checks. No device-kernel build or arithmetic precision change. Fixed full-coordinate FP64/zero/basis gates, balanced5x8 timings, >=1.05aggregate and <=1.05eachfullcase with >1s conditional first-forward gain after conservative tail penalties. Actual model inputs and end-to-end gain remain unqualified; only a positive component merits actual model validation.',
        CPU_build_label='large-sft50-GPU0-Marlin-forward-build-20261020-v1',GPU_screen_label='large-sft50-GPU0-Marlin-forward-screen-20261020-v1',
        GPU_screen_admission_requires_successful_CPU_build=True,FIFO_preserved=True,unrelated_services_changed=False),
    best_short_readout=ref(A/'decode_reuse_readout_v1.json'),best_short_MFU_percent=read(A/'decode_reuse_readout_v1.json')['measured_loop_MFU_percent'],
    sustained600_admitted=False,longer_native_quality_seeds7_11_qualified=False,whole_job_equivalent_quality_time_energy_qualified=False,
    goal_completed=False,MFU_qualified=False,training_quality_qualified=False)
output=A/'first_principles_review_v169.json'
with output.open('x') as file:file.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(json.dumps(dict(review=ref(output),goal_status='active',all18_gradient_words_exact=True,all880_endpoint_words_exact=False)))
