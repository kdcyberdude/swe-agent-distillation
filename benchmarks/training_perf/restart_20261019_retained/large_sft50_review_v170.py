"""Reject slower GPU0 forward paths and review retained copy traffic/cache bounds."""
from datetime import datetime,timezone
import hashlib,json
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015';Q=A.parent/'gpu_queue/jobs'
def read(path):return json.loads(Path(path).read_text())
def ref(path):
    path=Path(path)
    with path.open('rb') as file:digest=hashlib.file_digest(file,'sha256').hexdigest()
    return dict(path=str(path),sha256=digest)
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
native_path=A/'GPU0_Marlin_forward_readout_v1.json';dense_path=A/'GPU0_dense_forward_readout_v1.json'
native=read(native_path);dense=read(dense_path)
assert native['complete'] and dense['complete'] and not native['passed'] and not dense['passed']
assert all(row['all_proxy_FP64_zero_basis_and_tails_passed'] and not row['shortlisted'] for report in (native,dense) for row in report['modes'])
jobs=[]
for label in ('large-sft50-GPU0-Marlin-forward-screen-20261020-v1','large-sft50-GPU0-dense-forward-screen-20261020-v1'):
    directory=Q/label;receipt=read(directory/'receipt.json');raw=read(directory/'worker/result.json')
    assert receipt['exit_code']==0 and not receipt['timed_out'] and raw['complete'] and not raw['passed']
    jobs.append(dict(job=ref(directory/'job.json'),receipt=ref(directory/'receipt.json'),result=ref(directory/'worker/result.json'),
        whole_queue_seconds=receipt['wall_seconds'],operation_seconds=raw['seconds'],peak_GPU_reserved_bytes=raw['peak_GPU_reserved_bytes'],peak_host_RSS_bytes=raw['peak_host_RSS_bytes']))
traffic_path=A/'GPU0_cache_traffic_readout_v1.json';traffic=read(traffic_path) if traffic_path.exists() else None
if traffic:assert traffic['all16_packet_annotations_verified'] and not traffic['causal_cache_gain_proven']
traffic_job=Q/'large-sft50-GPU0-cache-traffic-20261020-v1';assert (traffic_job/'job.json').exists()
memory_path=A/'additional_cache_memory_review_v1.json';memory=read(memory_path)
assert {row['rank']:row['conditional_worst_record_bound_fits'] for row in memory['candidates']}=={0:False,1:False,4:True,5:True}
report=dict(schema='large_sft_first_principles_review_v170',utc=datetime.now(timezone.utc).isoformat(),source=ref(archive),previous=ref(A/'first_principles_review_v169.json'),
    goal_status='active',current_goal_turn_classification='progress',
    native_forward_launch_families=dict(readout=ref(native_path),CPU_build_closure=ref(A/'GPU0_Marlin_build_closure_v1.json'),
        operation_closure=ref(A/'GPU0_Marlin_forward_closure_v1.json'),CPU_tests=ref(A/'GPU0_Marlin_forward_CPU_v1.log'),
        all14_shapes_and_tails_proxy_FP64_zero_basis_passed=True,modes=native['modes'],model_integration_admitted=False,
        decision='Reject64row128-thread/oneCTA and48row128-thread/twoCTA paths: aggregate speedups.85792/.91752, including slower full cases. No further actual-model/input or quality run for these failed costs. Existing native dispatcher remains.'),
    decode_plus_dense_forward=dict(readout=ref(dense_path),operation_closure=ref(A/'GPU0_dense_forward_closure_v1.json'),
        CPU_tests=ref(A/'GPU0_dense_forward_CPU_v1.log'),all14_shapes_and_tails_proxy_FP64_zero_basis_passed=True,
        all_grouped_v4_BF16_weight_words_exact_to_original_raw_decode=True,modes=dense['modes'],model_integration_admitted=False,
        decision='Reject v4decode+BF16GEMM: aggregate speedup.81723, conditional first-forward estimate loses1.565s/update after tail penalties. Even cached BF16GEMM diagnostic is only.98597x, with no full-stage memory admission. No model integration, frozen weight export, precision change or native-control rerun needed.'),
    bounded_actual_costs=jobs,
    sampled_cache_copy_analysis=dict(readout=ref(traffic_path) if traffic else None,cost_review=ref(A/'GPU0_cache_traffic_cost_review_v1.json'),
        queue_job=ref(traffic_job/'job.json'),launch_present=(traffic_job/'launch.json').exists(),receipt_present=(traffic_job/'receipt.json').exists(),
        closure=ref(A/'GPU0_cache_traffic_closure_v1.json') if (A/'GPU0_cache_traffic_closure_v1.json').exists() else None,
        CPU_tests=ref(A/'GPU0_cache_traffic_CPU_v1.log'),analysis_complete=bool(traffic),
        analysis_seconds=traffic['seconds'] if traffic else None,CPU_seconds=traffic['CPU_seconds'] if traffic else None,
        peak_RSS_bytes=traffic['peak_RSS_bytes'] if traffic else None,
        all_selected_copy_records=traffic['all_selected_copy_records'] if traffic else None,
        read_owner_groups=len(traffic['read_owners']) if traffic else None,
        scope=traffic['scope'] if traffic else 'CPU analysis enqueued behind existing FIFO work; no copy budget or prospective gain inferred before its result.',
        whole_update_copy_budget_or_causal_saving_claimed=False),
    extra_cache_memory=dict(review=ref(memory_path),candidates=memory['candidates'],GPU2_failed_cache32_retry_admitted=False,
        reason='Per measured40/40/35/32 live slots, absolute all-escape48384-value1024-row records plus128MiB transient allowance and original externalKV/32MiBmargin reject extraGPU0layer20 andGPU1layer35. GPU4local46 andGPU5local52 fit only a conditional live-allocation bound. OriginalGPU2cache32 also fit its conditional bound then OOMed; reserved pools/fragmentation and actual memory are unqualified. Do not use neighboring-layer compression ratios as a hard fit proof or increase caps. Any model decision must account for actual attributed host traffic and complete synchronization, retaining all31existing sites/global47 and current exact-weight/row/observer controls.'),
    unchanged_best_short=ref(A/'decode_reuse_readout_v1.json'),best_short_MFU_percent=read(A/'decode_reuse_readout_v1.json')['measured_loop_MFU_percent'],
    no_new_full_model_run_for_failed_forward_candidates=True,sustained600_admitted=False,
    remaining=['Select the next bounded optimization from actual traffic and conservative memory evidence; no unchanged failed GPU0forward/GPU2cache32 repetition.',
        'Verify proposed best end-to-end implementation/numerics, continuous600s/all10one-minute windows and same-windowDRAM/PCIe/energy.',
        'Matched longer original-native held-out quality across seeds7/11 and whole-job time/energy to equivalent quality remain unqualified.'],
    goal_completed=False,MFU_qualified=False,training_quality_qualified=False)
output=A/'first_principles_review_v170.json'
with output.open('x') as file:file.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(json.dumps(dict(review=ref(output),goal_status='active',failed_forward_paths_rejected=True)))
