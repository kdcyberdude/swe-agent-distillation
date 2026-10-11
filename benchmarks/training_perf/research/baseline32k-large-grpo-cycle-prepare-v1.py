"""Bounded CPU preparation; retain actual task lineage and unresolved cycle seams."""
import ast
import hashlib
import json
import os
import resource
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
JOBS = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs'
PREFIX = 'baseline32k-large-grpo-cycle-'


def read(path):
    path = Path(path)
    assert path.stat().st_size < 512 * 2**10, path
    return json.loads(path.read_text())


def link(path):
    path = Path(path).resolve()
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    return dict(path=str(path), sha256=digest)


def write(name, value):
    path = HERE / (PREFIX + name)
    with path.open('x') as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n')
    return link(path)


def main():
    began = time.monotonic()
    assert sorted(os.sched_getaffinity(0)) == [45] and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    closed = read(HERE / (PREFIX + 'capacity-closed-v2.json'))
    assert closed['optimizer_steps'] == closed['complete_cycles'] == 0
    assert closed['all_retained_source_hashes_match'] and len(closed['rank_results']) == 6
    task6 = []
    for epoch in (0, 1):
        path = HERE / f'grpo31-base-remaining-independent-TRAIN-epoch{epoch}-resume-20261008-readout-audit-result-v1.json'
        audit = read(path)
        receipt = read(audit['GPU_receipt']['path'])
        assert receipt['exit_code'] == 0 and audit['status'] == 'ACTUAL_CLOSED_ORIGINAL_TRAIN_EPOCH_AUDITED'
        for row in audit['episodes']:
            task6.append(dict(attempt=row['attempt_index'], seed=row['seed'], reward=row['reward'], audit=link(path)))
    assert [r['attempt'] for r in task6] == list(range(6))
    assert [r['seed'] for r in task6] == list(range(2026092900, 2026092906))
    assert [r['reward'] for r in task6] == [1] * 6
    old = read(HERE / 'grpo31-TRAIN7-independent-epoch2-resume-20261008-preparation-v3.json')
    prefix = old['prior_partial_group']
    assert link(prefix['path'])['sha256'] == prefix['sha256']
    assert link(prefix['source_admission']['path']) == prefix['source_admission']
    cpu = JOBS / 'grpo31_TRAIN7_fastapi13786_epoch1_CPU_typed_prefix2_resume_20261008_v1'
    assert read(cpu / 'receipt.json')['exit_code'] == 0
    failures = []
    for label in ('grpo31_TRAIN7_fastapi13786_epoch2_resume_20261008_v3',
                  'grpo31_TRAIN7_fastapi13786_epoch2_action_journal_resume_20261009_v5'):
        job = JOBS / label
        receipt, phase = read(job / 'receipt.json'), read(job / 'worker/result.json')
        assert receipt['exit_code'] == 1 and phase['completed'] is False
        assert phase['error']['message'] == 'Original episode did not complete; retain failure'
        episode = Path(phase['episode_directory'])
        result = read(episode / 'bounded-episode-result.json')
        terminal = result['result']
        assert terminal['rollout_index'] == 2 and terminal['seed'] == 2026092902
        assert terminal['status'] == 'timeout' and terminal['failure_counted'] is True
        run = Path(terminal['output_directory'])
        raw = read(run / 'result.json')
        assert raw['status'] == 'running' and 'verification' not in raw
        failures.append(dict(receipt=link(job / 'receipt.json'), phase=link(job / 'worker/result.json'),
            bounded_episode=link(episode / 'bounded-episode-result.json'), original_runner=link(run / 'result.json'),
            attempt=2, seed=2026092902, status='timeout', failure_counted=True,
            actual_grader_reward=None, complete_CURRENT_binding=False,
            original_episode_wall_seconds=terminal['actual_wall_seconds']))
    contract_path = ROOT / 'grpo_workstation_lab/configs/evaluation_contract_v2.json'
    contract = read(contract_path)
    train = sorted((t for cluster in contract['partitions']['train'] for t in cluster['tasks']),
                   key=lambda task: task['task_number'])
    current = next(t for t in train if t['task_number'] == 7)
    following = next(t for t in train if t['task_number'] > 7)
    assert current['instance_id'] == 'fastapi_13786' and following['task_number'] == 8
    ids_path = ROOT / 'benchmarks/task_ids.json'
    ids = json.loads(ids_path.read_text())
    if isinstance(ids, dict):
        ids = ids.get('task_ids', ids.get('instance_ids'))
    assert ids[6] == current['instance_id'] and ids[following['task_number'] - 1] == following['instance_id']
    lineage = write('task-lineage-v1.json', dict(
        schema='baseline32k_large_GRPO_original_task_lineage_v1', refreshed_utc=datetime.now(timezone.utc).isoformat(),
        canonical_task_index=link(ids_path), original_TRAIN_contract=link(contract_path),
        completed_task6=dict(task_number=6, instance_id='rich_3882', attempts=task6,
            reward_population_variance=0, original_zero_advantage_optimizer_steps=0),
        current_task7=dict(task=current, earned_attempt_indices=[0, 1], earned_prefix=prefix,
            earned_CPU_receipt=link(cpu / 'receipt.json'), incomplete_original_attempt2_failures=failures,
            unstarted_suffix=[3, 4, 5], no_reward_invented=True,
            original_retry_count=old['original_objective']['retry_count'],
            contiguous_qualified_prefix_remains_2=True),
        next_canonical_TRAIN_task_after_current_disposition=following,
        next_fresh_complete_cycle_dependency='Resolve original task7 terminal-failure/remaining-suffix handling before advancing; no repeated successful episodes or reward-based task selection.',
        historical_prefix_wall_time_cannot_be_joined_with_current_counter_interval=True,
        complete_cycle_qualified=False, numerical_qualified=False, quality_qualified=False))
    source_records = {}
    cli = {}
    for suffix in ('learner-v1.py', 'attention-v1.py', 'resident-v1.py'):
        path = HERE / (PREFIX + suffix)
        ast.parse(path.read_text())
        result = subprocess.run(['/usr/bin/python3', str(path)], capture_output=True, text=True, timeout=20)
        assert result.returncode == 0 and not result.stderr
        value = json.loads(result.stdout)
        assert value['default_off'] and value['GPU_calls'] == 0
        cli[suffix] = value
        source_records[str(path)] = link(path)['sha256']
    source_records[str(Path(__file__).resolve())] = link(__file__)['sha256']
    proof = write('source-proof-v1.json', dict(
        schema='baseline32k_large_GRPO_native_cycle_CPU_integration_v1', source_preparation_passed=True,
        actual_default_off_CLIs=cli, task_lineage=lineage,
        original_learner_pipeline='resum_grpo_training_v1',
        private_changes=['Complete resident scope through original FW/BW and both original T4 reload forwards',
            'One replicated gradient norm on rank0 in FP32 followed by GPU broadcast',
            'Original attention geometry guards widened to all segment lengths2..32768; arithmetic body unchanged'],
        original_K6_q_rewards_compaction_clipping_Adam_export_and_restore_unchanged=True,
        source_sha256=source_records, actual_GPU_numerical_or_cycle_execution=False,
        GPU_framework_Docker_HTTP_calls=0, payloads_rehashed_for_capacity_closure=0,
        CPU=dict(affinity=[45], math_threads=1, wall_seconds=time.monotonic() - began,
            peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)))
    preparation = write('PREP-v1.json', dict(
        schema='baseline32k_large_GRPO_native_complete_cycle_preparation_v1',
        default_off=True, dispatch_allowed=False, root_authorized_once=False,
        source_proof=proof, task_lineage=lineage,
        capacity_closure=link(HERE / (PREFIX + 'capacity-closed-v2.json')),
        context_cap=32768, minimum_productive_complete_cycle_seconds=600,
        original_group_size=6, original_objective=old['original_objective'],
        original_actor_resources=old['resources'],
        proposed_exclusive_cycle_envelope=dict(gpus=list(range(6)), GPU6_excluded=True,
            cpu_threads=26, max_RAM_GiB=160, total_queue_seconds=5400,
            original_episode_seconds=1800, worker_cycle_seconds=5100,
            notes='Original actor and summary services stop before all6 learner setup; resources never overlap another performance comparison.'),
        current_integration_sources=source_records,
        qualification=dict(numerical=False, pilot_training_quality=False, broader_quality=False, complete_cycle=False),
        MFU=None, physical_bandwidth=None,
        blocking_dependencies=[
            'Original task7 seed2 was counted as a timeout with no grader reward or complete CURRENT join; original retry_count0 and successful prefix must be preserved.',
            'Fresh current-boot service templates/model stat/header/graphics owners and root source authority; historical authorities cannot authorize a launch.',
            'Root-created original factory25 native policy/raw transport and bound resident callbacks under exact six-rank leases.',
            'Actual variable-length numerical check including T2 padding and T4 reload, then original all-action actor/learner audit.',
            'Original inherited update still enforces cgroup/resource/source admissions; no root admission registry has been written.',
            'Learner export, genuine Adam/RNG restore and actor reload must close under the new source identities.',
            'Whole-cycle useful inference FLOPs must count actual uncached prefill/decode work; phase bytes and board energy need current, complete common boundaries.'],
        counters=dict(scope='Current complete cycles only; original rollout/tools/grader/update/export/reload/restore/ordinary stalls included',
            productive_measurement_start='First complete fresh cycle begins',
            productive_measurement_end='After at least600seconds and an integer number of complete cycles',
            setup_whole_job_and_learner_time_reported_separately=True,
            copied_source_or_capacity_seconds_are_not_cycle_samples=True)))
    print(json.dumps(dict(preparation=preparation, source_proof=proof, task_lineage=lineage)))


if __name__ == '__main__':
    main()
