"""Close representative global arithmetic lineage and recover one authorized600."""
from datetime import datetime,timezone
import hashlib,json,time
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015';Q=A.parent/'gpu_queue/jobs'
def read(path):return json.loads(Path(path).read_text())
def ref(path):
    path=Path(path)
    with path.open('rb') as file:digest=hashlib.file_digest(file,'sha256').hexdigest()
    return dict(path=str(path),sha256=digest)
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
numerical_path=A/'current_global_FP64_lineage_v1.json';numerical=read(numerical_path)
assert numerical['global_attention_fixed_FP64_qualified_for_retained_representative_inputs'] and numerical['shared_implementation_pins_checked']==377
assert numerical['original_closed_reader_reproduced'] and numerical['actual_current_high_only_backend_scopes']==180
assert numerical['fixed_FP64_metrics']==32 and numerical['actual_model_FP64_metrics']==16 and numerical['full_word_or_zero_checks']==512
approval_path=A/'cache33_backend10_user_approval_v3.json';approval=read(approval_path)
assert approval['user_answer']=='Yes—pause backend 10 after its workflow, then restore it'
label=approval['GPU_job'];assert label=='large-sft50-cache33-isolatedCPU-sustained-seed7-20261020-v4';directory=Q/label
assert all(not (Q/f'large-sft50-cache33-isolatedCPU-sustained-seed7-20261020-v{version}').exists() for version in (2,3))
def process(pid,name):
    path=Path('/proc')/str(pid);present=path.exists()
    matches=present and any(arg.endswith(name.encode()) for arg in (path/'cmdline').read_bytes().split(b'\0'))
    return dict(PID=pid,present=present,command_matches=matches)
restorer=read(A/'cache33_backend10_restoration_ready_v3.json');live_restorer=process(restorer['PID'],'large_sft50_restore_backend10_v3.py')
assert live_restorer['command_matches']
chain=read(A/'cache33_quality_chain_seed7_start_v1.json');live_chain=process(chain['chain_PID'],'large_sft50_chain_cache33_quality_seed7_v1.py')
assert live_chain['command_matches']
producer=process(chain['producer_PID'],'large_sft50_prepare_cache33_sustained_seed7_v4.py')
launch=read(directory/'launch.json') if (directory/'launch.json').exists() else None
GPU_process=process(launch['pid'],'large_sft_fresh_cache33_service_isolated_run.py') if launch else None
assert producer['command_matches'] or GPU_process and GPU_process['command_matches'] or (directory/'receipt.json').exists()
memory=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024
report=dict(schema='large_sft_first_principles_review_v172',utc=datetime.now(timezone.utc).isoformat(),source=ref(archive),
    previous=ref(A/'first_principles_review_v171.json'),goal_status='active',current_goal_turn_classification='progress',
    unchanged_best_observed_short_MFU_percent=read(A/'cache33_readout_v1.json')['measured_loop_MFU_percent'],
    global_attention_numerical_closure=dict(readout=ref(numerical_path),CPU_log=ref(A/'current_global_FP64_lineage_CPU_v1.log'),
        original_fixed_FP64_and_word_zero_checks_reclosed=True,shared_source_pins=377,actual_runtime_backend_scopes=180,
        fixed_FP64_metrics=32,actual_model_metrics=16,full_word_or_zero_checks=512,
        worst_relative_L2=numerical['worst_relative_L2_by_component'],scope=numerical['scope'],
        stale_generic_reader_flag_rewritten=False,new_GPU_run_needed=False,CPU_wall_seconds=numerical['wall_seconds']),
    user_approved_narrow_window=dict(approval=ref(approval_path),backend_id=10,physical_GPU=6,
        actual_initial_state='Already disabled in application API/FDS with port7006 closed; no disable API call or service signal was necessary.',
        restoration=live_restorer,restoration_ready=ref(A/'cache33_backend10_restoration_ready_v3.json'),
        handoff=ref(A/'cache33_backend10_restorer_handoff_v1.json'),restoration_deadline_remaining_seconds=restorer['deadline_monotonic']-time.monotonic(),
        managed_API_reenable_authorized=True,broad_systemd_unit_changes=False,other_backend_changes=False),
    interrupted_preparations=dict(reboot=dict(original_boot=approval['original_boot_id'],current_boot=approval['current_boot_id'],
        preparer_log=ref(A/'cache33_sustained_seed7_prepare_v2.log'),GPU_job_enqueued=False,old_watchdog_killed_by_reboot=True),
        source_binding_failure=dict(preparer_log=ref(A/'cache33_sustained_seed7_prepare_v3.log'),GPU_job_enqueued=False,
            error='NameError: legacy; wrapper did not expose original source pin binding',
            correction='v4 exposes both original external bindings. Failed source/output bytes retained; new artifact names. Same model/collector/CPU topology/cost/acceptance.'),
        reused_original_single_attempt_authorization=True),
    current_bounded_successor=dict(job_label=label,plan=ref(A/(label+'.plan.json')),manifest=ref(A/(label+'.manifest.json')),
        producer=producer,queue_entry_present=(directory/'job.json').exists(),launch_present=launch is not None,
        GPU_process=GPU_process,terminal_receipt_present=(directory/'receipt.json').exists(),MemAvailable_bytes=memory,
        unchanged_RAM_admission_guard_bytes=192*2**30,worker_seconds=1220,controller_seconds=1280,queue_seconds=1310,
        all_original_owner_counter_finite_payload_objective_and_memory_guards_preserved=True),
    automatic_quality_successor=dict(start=ref(A/'cache33_quality_chain_seed7_start_v1.json'),process=live_chain,
        requires_successful_GPU_and_CPU_closure=True,requires_actual_common600_above50_and_all_ten_windows_and_counters_energy=True,
        supported_actual_steps=[12,13],same_actual_seed_and_update_original_native_worker_seconds=3300,heldout_scorer_seconds=600,
        no_native_budget_before_performance_gate=True,evaluator_waits_for_native_GPU_and_reader_success=True,
        FIFO_preserved=True,poll_seconds=60,quality_not_yet_qualified=True),
    CPU_tests={name:ref(A/name) for name in ('cache33_backend10_restore_CPU_v1.log','cache33_reboot_recovery_CPU_v2.log','cache33_quality_chain_CPU_v1.log')},
    remaining=['Actual continuous600/all10windows/same-windowDRAM-PCIe/boardenergy qualification.',
        'Matched longer original-native heldout quality across seeds7/11; gradient trajectory failures remain diagnostics.',
        'Whole-job time/energy to equivalent quality. Representative global fixed-FP64 lineage is now closed without another GPU run.'],
    full_frozen_model_exports_created=False,goal_completed=False,MFU_qualified=False,training_quality_qualified=False)
output=A/'first_principles_review_v172.json'
with output.open('x') as file:file.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(json.dumps(dict(review=ref(output),goal_status='active',representative_global_FP64_closed=True,GPU_launched=launch is not None,restorer_live=True)))
