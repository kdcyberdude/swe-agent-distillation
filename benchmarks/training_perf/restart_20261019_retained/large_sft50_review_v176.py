"""Close current GPU4 pending-KV accuracy; reject insufficient cost promotion."""
from datetime import datetime,timezone
import hashlib,json,statistics
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
D=A.parent/'gpu_queue/jobs/large-sft50-GPU4-pending-KV-20261020-v1'
def read(path):return json.loads(Path(path).read_text())
def ref(path):
    path=Path(path)
    with path.open('rb') as file:digest=hashlib.file_digest(file,'sha256').hexdigest()
    return dict(path=str(path),sha256=digest)
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
path=A/'GPU4_pending_KV_readout_v1.json';proof=read(path);raw=read(D/'worker/result.json');receipt=read(D/'receipt.json')
assert receipt['exit_code']==0 and proof['passed'] and raw['complete'] and raw['passed']
assert proof['both_native_and_candidate24_fixed_FP64_metrics_passed'] and proof['full_zero_forward_statistics_and_natural_tail_checks_passed']
assert not proof['prospective_cost_gate_passed'] and not proof['actual_model_admitted']
actual=next(row for row in raw['cases'] if row['kind']=='actual');assert actual['pattern']=='47'
costs=proof['performance'];assert len(costs)==4 and all(row['speedup']<1.10 and row['projected_12_global_docs_saving_seconds']<1.25 for row in costs)
metrics=[]
for row in raw['cases']:
    for arm in ('native_FP64','FP64'):
        for entry in row.get(arm,{}).values():metrics.extend(entry['metrics'].values())
assert len(metrics)==24 and all(row['passed'] and row['significant_outlier_count']==row['exact_zero_row_leakage_count']==0 for row in metrics)
report=dict(schema='large_sft_first_principles_review_v176',utc=datetime.now(timezone.utc).isoformat(),source=ref(archive),previous=ref(A/'first_principles_review_v175.json'),
    goal_status='active',current_goal_turn_classification='progress',valid_sustained_control_MFU_percent=49.47919167902665,
    pending_epilogue=dict(readout=ref(path),worker_report=ref(D/'worker/result.json'),receipt=ref(D/'receipt.json'),cost_review=ref(A/'GPU4_pending_KV_cost_review_v1.json'),
        original_worker_source=ref(H/'large_sft_pending_KV_probe.py'),current_worker_source=ref(H/'large_sft_fresh_GPU4_pending_KV_probe.py'),
        closure_source=ref(H/'restart_20261019_retained/large_sft50_close_GPU4_pending_KV_v1.py'),CPU_tests=ref(A/'GPU4_pending_KV_CPU_v1.log'),
        wall_seconds=receipt['wall_seconds'],worker_seconds=raw['seconds'],physical_GPU=4,
        both_arms24_actual_and_outlier_FP64_metrics_passed=True,significant_outliers=0,exact_zero_row_leakage=0,
        all_forward_and_FP32_statistics_words_exact=True,full_zero_case_passed=True,natural_tails_passed=True,
        actual_global47_Doc2_gradient_word_diagnostics=actual['native_comparison'],
        performance=costs,mean_standalone_backward_speedup=statistics.mean(row['speedup'] for row in costs),
        mean_projected12_global_document_GPU4_saving_seconds=statistics.mean(row['projected_12_global_docs_saving_seconds'] for row in costs),
        predeclared_each_pair_minimum_backward_speedup=1.10,predeclared_each_pair_minimum_projected_stage_saving_seconds=1.25,
        numerical_screen_passed=True,cost_screen_passed=False,model_integration_admitted=False,
        decision='All actual/synthetic numerical gates passed but each balanced backward pair gains only8.86-9.03percent and projects.98986-1.00734sGPU4service saving, below both declared gates. Keep as a numerically qualified component, not a promoted model. No post-result gate relaxation or expensive unchanged model/600 rerun. Geometry-derived service projections omit full-model interference/synchronization and are not end-to-end savings.'),
    next_question=dict(source=ref(H/'large_sft_high_softmax_stats.py'),CPU_tests_source=ref(H/'test_large_sft_high_softmax_stats.py'),
        actual_profile=ref(A/'GPU4_packet_trace_analysis_v1.json'),
        hypothesis='The current single-BF16 global forward/fallback consumes only the high probability plane, but the original native statistics exporter still allocates/stores the unused low plane. The existing high-softmax-stats prototype removes those low stores/allocation while retaining native high/statistics/probability arithmetic. Assess it on current actual operands and both fused/cached paths before a combined epilogue cost screen.',
        implementation_context_caution='Bind high-only output only in the single-product token frame; dual-product controls must retain their original exporter. Full actual-word/statistics/zero/tail proof and a paired forward/backward cost screen are needed before model use. Do not patch the shared live global exporter or infer a speedup from traffic reduction.',
        new_GPU_proof_admitted=False,combined_model_admitted=False,hardware_limit_or_guaranteed_saving_claimed=False),
    remaining=['Actual above50 useful MFU over600seconds/all10windows with same-window DRAM/PCIe and energy.',
        'Matched longer original-native heldout quality seeds7/11 and whole-job time/energy to equivalent quality.'],
    GPU6_or_application_changes=False,new_frozen_model_exports=False,MFU_qualified=False,training_quality_qualified=False,goal_completed=False)
output=A/'first_principles_review_v176.json'
with output.open('x') as file:file.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(json.dumps(dict(review=ref(output),numerical_screen_passed=True,cost_screen_passed=False,model_admitted=False,goal_status='active')))
