"""Record the scoped high-store composition and its real FIFO/watcher state."""
from datetime import datetime,timezone
import hashlib,json
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
D=A.parent/'gpu_queue/jobs/large-sft50-GPU4-high-stats-20261020-v1'
def read(path):return json.loads(Path(path).read_text())
def ref(path):
    path=Path(path)
    with path.open('rb') as file:digest=hashlib.file_digest(file,'sha256').hexdigest()
    return dict(path=str(path),sha256=digest)
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
job=read(D/'job.json');plan_path=Path(job['command'][job['command'].index('--plan')+1]);plan=read(plan_path)
assert job['gpus']==list(range(6)) and job['timeout_seconds']==270 and plan['worker_seconds']==240 and plan['physical_gpus']==[4]
assert plan['cost_scope']=='forward_plus_backward' and plan['minimum_GPU4_total_service_saving_seconds']==1.25
assert '4 passed' in (A/'GPU4_high_stats_CPU_v1.log').read_text()
for module in ('large_sft_fresh_GPU4_high_stats_frame.py','large_sft_fresh_GPU4_high_stats_probe.py'):
    path=H/module;assert job['source_sha256'][str(path)]==ref(path)['sha256']
watchers=[];boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
for path in Path('/proc').iterdir():
    if not path.name.isdigit():continue
    try:
        args=(path/'cmdline').read_bytes().split(b'\0')
        if any(arg.endswith(b'/large_sft50_close_GPU4_high_stats_v1.py') for arg in args):
            start=(path/'stat').read_text().rsplit(')',1)[1].split()[19]
            watchers.append(dict(PID=int(path.name),boot_id=boot,start_ticks=int(start),exact_script_argument_verified=True))
    except (FileNotFoundError,ProcessLookupError,PermissionError):pass
receipt=read(D/'receipt.json') if (D/'receipt.json').exists() else None
path=A/'GPU4_high_stats_readout_v1.json';closed=read(path) if path.exists() else None
assert watchers or receipt,'Revalidate a missing watcher before recording a wait'
report=dict(schema='large_sft_first_principles_review_v177',utc=datetime.now(timezone.utc).isoformat(),source=ref(archive),previous=ref(A/'first_principles_review_v176.json'),
    goal_status='active',current_goal_turn_classification='progress',valid_sustained_control_MFU_percent=49.47919167902665,
    previous_pending_component=dict(readout=ref(A/'GPU4_pending_KV_readout_v1.json'),numerical_screen_passed=True,cost_screen_passed=False,unchanged_model_retry_admitted=False),
    scoped_high_stats_binding=dict(frame=ref(H/'large_sft_fresh_GPU4_high_stats_frame.py'),prototype=ref(H/'large_sft_high_softmax_stats.py'),
        CPU_tests=ref(A/'GPU4_high_stats_CPU_v1.log'),new_CPU_regressions=3,unchanged_prototype_regressions=1,
        scope='Only the exporter factory inside the already single-product token frame changes. Its full-operation control is independently constructed with original exporters. No shared module or dual-product exporter is patched. Original high-only PDS, query256 order, pending banks, statistics ownership and cleanup remain.',
        arithmetic_scope='Removing the unused low allocation/stores is intended to preserve represented values. The separately qualified pending epilogue may change dK/dV rounding. Neither claim is inferred from source tests alone.',
        unused_cached_exporter_runtime_qualified=False),
    current_operation=dict(job=ref(D/'job.json'),plan=ref(plan_path),cost_review=ref(A/'GPU4_high_stats_cost_review_v1.json'),preflight=ref(A/'GPU4_high_stats_preflight_v1.json'),
        source=ref(H/'large_sft_fresh_GPU4_high_stats_probe.py'),preparer=ref(H/'restart_20261019_retained/large_sft50_prepare_GPU4_high_stats_v1.py'),
        actual_retained_global47_Doc2_lineage_required=True,
        high_only_arm_full_forward_gradient_statistics_word_identity_required=True,
        combined_native_and_candidate24_fixed_FP64_actual_outlier_metrics_required=True,full_zero_and_natural_tails_required=True,
        worker_seconds=240,queue_seconds=270,GPU4_GiB=10,host_GiB=16,CPU_threads=2,
        cost_scope='Paired forward plus backward service; provider construction and native pending-bank initialization outside the per-phase clocks, unreported warm pair and order-reversed pairs on32140/32212 shapes. Costs use seeded normal geometry; accuracy also uses retained actual operands.',
        minimum_each_pair_projected12_global_document_total_service_saving_seconds=1.25,both_phases_nonregressing_required=True,
        old_backward_only_candidate_promoted_or_accuracy_gates_relaxed=False,
        queued_in_original_FIFO=True,launch_present=(D/'launch.json').exists(),receipt=ref(D/'receipt.json') if receipt else None,
        readout=ref(path) if closed else None,operation_complete=bool(closed),
        model_integration_admitted=False,MFU_qualified=False,training_quality_qualified=False),
    local_closure=dict(source=ref(H/'restart_20261019_retained/large_sft50_close_GPU4_high_stats_v1.py'),verified_live_watchers=watchers,
        own_receipt_sleep_seconds=60,queue_reordering_or_external_notifications=False,
        rule='A successful worker is still subject to both-arm FP64, full high-only words, all phase costs and the declared saving check. The closure never launches a model. If it fails, inspect the existing output and preserve it; do not rerun GPU work for a reader bug.'),
    next_decision='Use the actual closed combined proof. If its declared cost gate fails, retain an unpromoted component and revise from measured costs. Only if it passes, prepare a bounded current33-cache GPU4-only model change, preserving all memory/objective/diagnostic guards. Pending-epilogue arithmetic changes require honest gradient/state diagnostics and longer native quality; original exact-to-control flags cannot be inherited as passing.',
    remaining=['Actual above50 useful MFU over600seconds with all10windows and same-window DRAM/PCIe/energy.',
        'Matched longer native heldout quality seeds7/11 and whole-job time/energy to equivalent quality.'],
    GPU6_or_application_changes=False,new_frozen_model_exports=False,goal_completed=False)
output=A/'first_principles_review_v177.json'
with output.open('x') as file:file.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(json.dumps(dict(review=ref(output),job_enqueued=True,launched=report['current_operation']['launch_present'],verified_live_watchers=watchers,goal_status='active')))
