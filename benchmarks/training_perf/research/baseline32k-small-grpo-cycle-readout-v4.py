"""Read small, closed GRPO receipts without touching active episode/group payloads.

A resumed execution is a cost ledger, not a contiguous ten-minute baseline.
Use the existing acting/learner FLOP readers on independently validated closed
payloads; this reader never invents their missing work or qualification.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def require(ok, message):
    if not ok:
        raise ValueError(message)


def small(path, sources, digest=None):
    path = Path(path).resolve()
    require(path.stat().st_size <= 2**21, 'Receipt exceeds small-metadata scope: '+str(path))
    raw = path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    require(digest is None or digest == actual, 'Pinned receipt changed: '+str(path))
    sources[str(path)] = dict(sha256=actual, bytes=len(raw))
    return json.loads(raw)


def energy(parent):
    ledger = parent.get('board_energy', {})
    return dict(completed=ledger.get('completed'),
        measured=ledger.get('measured_runtime_cycle_energy'),
        phases=ledger.get('phases', []),
        complete_parent_energy=ledger.get('complete_parent_energy'),
        scope=ledger.get('scope'), measurement_errors=ledger.get('measurement_errors', []))


def counter_summary(record):
    path = Path(record['output'])/'capture.jsonl'
    if record.get('exit_code') != 0:
        return dict(path=str(path), status='unknown_failed_counter')
    before = path.stat()
    with path.open('rb') as stream:
        stream.seek(max(0, before.st_size-16384))
        tail = stream.read(16384)
    after = path.stat()
    require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns), 'Closed counter changed')
    rows = [json.loads(line) for line in tail.splitlines()
            if line.startswith(b'{"type":"summary",')]
    require(len(rows) == 1 and rows[0]['incomplete_trailing_samples'] == 0, 'Final counter summary missing')
    return dict(gpu=record['gpu'], phase=record['phase'], path=str(path),
        final_summary=rows[0], actual_receipt_tail_bytes=len(tail),
        receipt_tail_sha256=hashlib.sha256(tail).hexdigest(),
        scope='Original collector validation; DRAM only on covered intervals. Whole-job edge/gap bytes and PCIe summary remain unknown.')


def readout(worker):
    worker = Path(worker).resolve()
    sources = {}
    # The outer measured wrapper writes closure only after run() and final drain.
    parent = small(worker/'full-cycle-parent.json', sources)
    closure = small(worker/'counter-closure.json', sources)
    require(parent['status'] in ('failed', 'cleanup_failed', 'full_cycle_pass'), 'Terminal parent required')
    ref = parent['baseline_binding']['resume_epoch']['prefix']
    prefix = small(ref['path'], sources, ref['sha256'])
    require(parent['cycle_id'] == prefix['logical_cycle_id'] and prefix['completed_indices'] == [0, 1]
            and prefix['pending_indices'] == [2, 3, 4, 5], 'Exact retained logical epoch required')
    old_path = next(path for path in prefix['required_source_sha256']
                    if path.endswith('/full-cycle-parent.json'))
    old = small(old_path, sources, prefix['required_source_sha256'][old_path])
    require(old['status'] == 'failed' and old.get('cleanup_errors') == []
            and old['cycle_id'] == parent['cycle_id'], 'Closed old execution with clean ownership required')
    current_seconds = parent['complete_parent_wall_seconds']
    old_seconds = prefix['original_failed_parent_seconds']
    regrade_seconds = prefix['native_regrade_seconds']
    require(old_seconds == old['complete_parent_wall_seconds']
            and all(type(v) in (int, float) and math.isfinite(v) and v > 0
                    for v in (current_seconds, old_seconds, regrade_seconds)), 'Actual bounded clocks required')
    cycle = parent.get('cycle', {})
    phases = {}
    for phase in ('update', 'restore'):
        result_path, arithmetic_path = [worker/phase/name
            for name in ('learner-result.json', 'arithmetic-context.json')]
        if result_path.exists():
            result = small(result_path, sources)
            arithmetic = (small(arithmetic_path, sources)
                if arithmetic_path.exists() and arithmetic_path.stat().st_size <= 2**21 else {})
            phases[phase] = dict(result=result, arithmetic_completed=arithmetic.get('completed'),
                arithmetic_calls_observed=arithmetic.get('attention_calls_observed'),
                arithmetic_path=str(arithmetic_path), scope='Closed original phase; audit, load, export and replay stay in elapsed cost.')
    update = phases.get('update', {}).get('result', {})
    steps = update.get('optimizer_steps')
    zero_skip = (steps == 0 and update.get('zero_variance_group') is True
                 and update.get('audit', {}).get('actual_loss_diagnostics', {}).get('status')
                 == 'zero_variance_skip_no_backward')
    diagnostics = update.get('audit', {}).get('actual_loss_diagnostics', {})
    physical_update = (steps == 1 and update.get('zero_variance_group') is False
        and update.get('fresh_process') is True and diagnostics.get('status') == 'actual_objective_inputs_verified'
        and phases.get('update', {}).get('arithmetic_completed') is True
        and update.get('real_calls') == update.get('physical_calls') == len(diagnostics.get('per_call', []))
        and len(diagnostics.get('per_call', [])) > 0
        and 0 < update.get('replicated_DDP_grad_norm_before_clip', 0) < math.inf
        and diagnostics.get('active_gradient_contribution_actions', 0) > 0)
    operational = parent['status'] == 'full_cycle_pass' and parent.get('cleanup_errors') == []
    return dict(schema='baseline32k_small_GRPO_closed_resumed_cost_readout_v4',
        refreshed_utc=datetime.now(timezone.utc).isoformat(), worker=str(worker),
        logical_cycle_id=parent['cycle_id'], task_number=31, task_id='fastapi_9425',
        parent_status=parent['status'], first_error=parent.get('error'),
        operational_cycle_complete=operational, genuine_update_reported=physical_update,
        genuine_updates=0 if zero_skip else (1 if physical_update else None),
        complete_update_work_coverage_verified=False,
        retained_attempt_indices=[0, 1], new_attempt_indices=[2, 3, 4, 5],
        actual_old_actor_identity=prefix['actual_old_actor_identity'],
        actual_current_actor_identity=cycle.get('resume_epoch', {}).get('actual_current_actor_identity'),
        retained_attempt1_episode_wall_seconds=None,
        current_job_parent_seconds=current_seconds,
        current_job_callback_seconds=cycle.get('current_job_cycle_wall_seconds'),
        old_failed_parent_seconds=old_seconds, CPU_native_regrade_seconds=regrade_seconds,
        noncontiguous_execution_cost_seconds=old_seconds+regrade_seconds+current_seconds,
        scheduling_gap_seconds=None, contiguous_baseline_seconds=None,
        sustained_600_second_baseline_qualified=False,
        current_job_board_energy=energy(parent), old_failed_job_board_energy=energy(old),
        whole_logical_cycle_energy_joules=None,
        board_energy_join_scope='Old and new counter coverage shown separately; regrade/scheduling/uncovered-edge energy unknown.',
        current_job_wait_phases=parent.get('phases', []), learner_phases=phases,
        counter_captures=closure.get('records', []), counter_errors=closure.get('errors', []),
        closed_counter_summaries=[counter_summary(record) for record in closure.get('records', [])],
        bandwidth_scope='Only finalized per-device captures. No bandwidth inferred from GPU busy or NVML memory busy.',
        active_counters_read=False,
        logical_GPU_allocation=[0, 2], exclusive_comparison_reservation=[0, 1, 2, 3, 4, 5],
        nominal_allocated_dense_BF16_TF_s=closure.get('allocated_dense_BF16_TF_s'),
        nominal_full_six_dense_BF16_TF_s=closure.get('full_hardware_dense_BF16_TF_s'),
        useful_acting_matrix_flops=None, useful_learner_loss_matrix_flops=0 if zero_skip else None,
        whole_cycle_useful_MFU_pct=None, training_loop_useful_MFU_pct=None,
        useful_work_readers=dict(acting=str(HERE/'baseline32k-small-grpo-cycle-flops-v1.py'),
            learner=str(HERE/'baseline32k-small-grpo-cycle-learner-flops-v1.py')),
        work_blockers=['Closed group/actual sampler terminal coverage must be joined by the existing FLOP readers.',
            'Compactor work unknown until complete context/trajectory coverage proves its actual calls.',
            'Resumed cost ledger cannot establish a contiguous ten-minute training baseline.'],
        numerical_qualified=False, pilot_quality_qualified=False, broader_quality_qualified=False,
        qualified_complete_cycle=False, speedup_pct=None, source_receipts=sources,
        GPU_Docker_framework_calls=0, large_episode_group_payloads_read=0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--closed-worker', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = readout(args.closed_worker) if args.closed_worker else dict(default_off=True, GPU_Docker_framework_calls=0)
    text = json.dumps(result, indent=2, allow_nan=False)+'\n'
    if args.output:
        with args.output.open('x') as stream:
            stream.write(text)
    else:
        print(text, end='')
