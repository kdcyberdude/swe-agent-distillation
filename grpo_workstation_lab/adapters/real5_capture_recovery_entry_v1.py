"""Continue fixed seeds01..05 after a read-only recovery of genuine episode00."""

import argparse
from datetime import datetime, timedelta, timezone
import json
import math
import os
from pathlib import Path
import time

import group_rollout_real5_v1 as original
import genuine_episode_world3_replay_v3 as recovery_input

ROOT, LAB = original.prior.ROOT, original.prior.LAB
UNIT = 'grpo-lab-real5k6capturerecovery-v1.service'
REQUIRED_SOURCES = (
    'adapters/real5_capture_recovery_entry_v1.py', 'adapters/real5_capture_runner_v3.py',
    'adapters/real5_complete_capture_v2.py', 'adapters/live_sampler_binding_v2.py',
    'adapters/genuine_episode_world3_replay_v1.py', 'adapters/genuine_episode_world3_replay_v2.py',
    'adapters/genuine_episode_world3_replay_v3.py',
    'adapters/group_rollout_real5_v1.py', 'adapters/group_rollout.py',
    'adapters/qatservicev92_witness.py', 'adapters/qatservicev92_launcher.py',
    'adapters/real5_live_witness_v1.py', 'adapters/real5_cleanup_v1.py',
)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def utc(value):
    parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
    require(parsed.tzinfo is not None and parsed.utcoffset() == timedelta(0), 'UTC activity timestamp required')
    return parsed


def preflight(path, now=None):
    path = Path(path).resolve()
    manifest = json.loads(path.read_text())
    require(LAB / 'experiments' in path.parents
        and manifest.get('schema_version') == 1
        and manifest.get('kind') == 'real5_K6_capture_recovery_parent_manifest_v1'
        and manifest.get('root_launch_authorized') is True and manifest.get('optimizer_admission') is False,
        'explicit root recovery collection admission required')
    pins = manifest['source_sha256']
    require(all(str((LAB / name).relative_to(ROOT)) in pins for name in REQUIRED_SOURCES), 'recovery source scope incomplete')
    for relative, sha in pins.items():
        recovery_input.pinned(ROOT / relative, pins)
    _, snapshot = recovery_input.linked_json(manifest['recovered_completion_snapshot'], pins)
    _, parent = recovery_input.linked_json(snapshot['original_capture_parent_manifest'], pins)
    require(parent.get('kind') == 'real5_K6_capture_parent_manifest_v3'
        and parent.get('root_launch_authorized') is True and parent.get('optimizer_admission') is False,
        'original root capture parent missing')
    for relative, sha in parent['source_sha256'].items():
        require(pins.get(str((LAB / relative).relative_to(ROOT))) == sha, 'original collector source pin differs')
    for relative, sha in parent['repository_source_sha256'].items():
        require(pins.get(relative) == sha, 'original repository source pin differs')
    receipt = snapshot['completed_receipt']
    case = recovery_input.complete_episode({'run_dir': receipt['run_dir'],
        'recovery_snapshot': manifest['recovered_completion_snapshot']}, parent, pins)
    require(case['attempt_index'] == 0 and case['seed'] == original.SEEDS[0]
        and receipt['calls'] == 24, 'only the complete original episode00 can seed recovery')
    result = json.loads(Path(snapshot['result']['path']).read_text())
    charged = result.get('elapsed_seconds')
    require(type(charged) in (int, float) and math.isfinite(charged) and 0 < charged <= original.EPISODE_SECONDS
        and manifest.get('original_episode_seconds_charged') == charged, 'charge actual original episode time against group budget')
    require(manifest.get('task_number') == 5 and manifest.get('instance_id') == original.TASK
        and manifest.get('seeds') == list(original.SEEDS) and manifest.get('remaining_seeds') == list(original.SEEDS[1:])
        and manifest.get('docker_slots') == 1 and manifest.get('collector_unit') == UNIT
        and manifest.get('base_url') == parent['base_url'] == 'http://127.0.0.1:8023/v1'
        and manifest.get('service_unit') == parent['service_unit'] == 'grpo-lab-qatservicev92.service'
        and manifest.get('server_config') == parent['server_config']
        and manifest.get('server_config_sha256') == parent['server_config_sha256']
        and manifest.get('original_service_owner') == parent['original_service_owner']
        and manifest.get('expected_gpu_uuids') == parent['expected_gpu_uuids'], 'fixed task, seeds, one Docker or actor identity differs')
    selection = json.loads((LAB / 'configs/next_group_selection.json').read_text())['primary']
    require(selection['task_number'] == 5 and selection['instance_id'] == original.TASK
        and selection['group_size'] == 6 and selection['seed_base'] == original.SEEDS[0]
        and selection['infrastructure_retry_limit_per_attempt'] == 0
        and selection['episode_timeout_seconds'] == original.EPISODE_SECONDS
        and selection['group_wall_seconds_max'] == original.GROUP_SECONDS
        and (selection['input_tokens_per_call'], selection['output_tokens_per_call'],
             selection['combined_tokens_per_call']) == (30720, 2048, 32768), 'frozen selection or combined32k budget differs')
    require(json.loads((ROOT / 'benchmarks/task_ids.json').read_text())[4] == original.TASK, 'canonical task index differs')
    group = Path(manifest['group_dir']).resolve()
    require(LAB / 'experiments' in group.parents and not group.exists()
        and group != Path(parent['group_dir']).resolve(), 'fresh separate recovery group required')
    remaining = original.GROUP_SECONDS - charged
    now = now or datetime.now(timezone.utc)
    require(utc(manifest['lease_deadline_utc']) - now >= timedelta(seconds=remaining + 120)
        and manifest.get('lease_id') and manifest.get('holder_id')
        and isinstance(manifest.get('parent_stop_command'), list) and manifest['parent_stop_command'],
        'root lease/deadline/stop record insufficient for remaining bounded work')
    config = Path(manifest['server_config'])
    require(original.prior.sha256(config) == parent['server_config_sha256'], 'original live server config changed')
    return manifest, snapshot, parent, group, config


def collect(*, group, snapshot, parent, service_witness, docker_witness, docker_cleanup,
            runner, validate, monotonic=time.monotonic, wall_now=None):
    """One new ledger, exactly five fresh episodes, no infrastructure retries."""
    require(all(callable(value) for value in (service_witness, docker_witness, docker_cleanup, runner, validate)),
        'live service, owned Docker, bounded runner and exact validator required')
    first = dict(snapshot['completed_receipt'])
    old_result = json.loads(Path(snapshot['result']['path']).read_text())
    old_ledger = json.loads(Path(snapshot['original_group_ledger']['path']).read_text())
    charged = old_result['elapsed_seconds']
    require(first['attempt_index'] == 0 and first['seed'] == original.SEEDS[0]
        and first['status'] == 'complete' and first['optimizer_admission'] is False
        and type(charged) in (int, float) and math.isfinite(charged) and 0 < charged <= original.EPISODE_SECONDS,
        'genuine original completion and actual time charge required')
    require(first['service_before'] == first['service_after'] and first['docker_cleanup']['reconciled'] is True,
        'original service or Docker completion differs')
    config_sha, port = parent['server_config_sha256'], 8023
    initial = original._binding(service_witness(), config_sha=config_sha, port=port)
    require(initial == first['service_after'], 'original service changed during read-only recovery interval')
    require(docker_witness(Path(parent['group_dir'])) and docker_witness(group), 'owned Docker orphan at recovery admission')
    now = wall_now or datetime.now(timezone.utc)
    idle = (now - utc(old_result['finished_at'])).total_seconds()
    require(idle >= 0, 'recovery admission precedes actual episode completion')
    started = monotonic()
    deadline = started + original.GROUP_SECONDS - charged
    group.mkdir(parents=True, exist_ok=False)
    first.update(completion_origin='root_read_only_capture_recovery', original_run_dir=first['run_dir'])
    ledger = {'schema_version': 1, 'kind': 'real5_K6_capture_recovery_group_v1', 'status': 'running',
        'task_number': 5, 'task': old_ledger['task'], 'seeds': list(original.SEEDS), 'retry_limit': 0,
        'snapshot_sha256': old_ledger['snapshot_sha256'], 'snapshot_head': old_ledger['snapshot_head'],
        'server_config_sha256': config_sha, 'server_port': port,
        'episode_timeout_seconds': original.EPISODE_SECONDS, 'group_activity_seconds_max': original.GROUP_SECONDS,
        'original_episode_seconds_charged': charged, 'remaining_activity_seconds_at_admission': original.GROUP_SECONDS-charged,
        'read_only_recovery_interval_wall_seconds_excluded': idle,
        'activity_budget_includes_new_runner_cleanup_and_validation': True,
        'optimizer_admission': False, 'numerical_actor_qualification': False, 'attempts': [first]}
    destination = group / 'group_real5_v1.json'
    original._save(destination, ledger)
    args = argparse.Namespace(task=original.TASK, group_dir=group, seed_base=original.SEEDS[0],
        base_url=parent['base_url'], server_config=Path(parent['server_config']), context=32768,
        input_cap=30720, output_cap=2048, max_steps=24, tool_timeout_seconds=60)
    rollouts = {first['rollout_id']}
    grader = (first['grader_version'], first['grader_image_id'])
    for index, seed in enumerate(original.SEEDS[1:], 1):
        entry = {'attempt_index': index, 'seed': seed, 'status': 'running'}
        ledger['attempts'].append(entry)
        original._save(destination, ledger)
        launched, run_dir = False, None
        try:
            require(monotonic() < deadline, 'remaining group activity deadline reached')
            require(docker_witness(group) and docker_witness(Path(parent['group_dir'])), 'owned Docker orphan before attempt')
            require(original.prior.sha256(args.server_config) == config_sha
                and original.prior.sha256(ROOT / 'data/snapshots' / f'{original.TASK}.tgz') == ledger['snapshot_sha256'],
                'config or prepared snapshot drift')
            before = original._binding(service_witness(), config_sha=config_sha, port=port)
            require(before == initial, 'original service changed before fresh attempt')
            entry['service_before'] = before
            run_dir = group / f'attempt_{index:02d}_seed_{seed}'
            run_dir.mkdir()
            argv = original.prior.command(args, index)
            entry.update(run_dir=str(run_dir), command=argv)
            original._save(destination, ledger)
            environment = {**os.environ, 'GRPO_LAB_BOUNDED_DOCKER': '1', 'GRPO_LAB_EXACT_CONTEXT': '1',
                'GRPO_LAB_K6_EXPECTED_BASE_URL': parent['base_url']}
            attempt_started = monotonic()
            require(attempt_started < deadline, 'remaining activity deadline reached before runner')
            launched = True
            code = runner(argv, run_dir, min(original.EPISODE_SECONDS, deadline-attempt_started), environment)
            entry['docker_cleanup'] = docker_cleanup(run_dir)
            require(entry['docker_cleanup'].get('reconciled') is True and docker_witness(group), 'owned Docker cleanup incomplete')
            require(monotonic() <= attempt_started + original.EPISODE_SECONDS and monotonic() <= deadline,
                'episode or remaining activity deadline exceeded')
            require(code == 0, f'runner exit {code}')
            after = original._binding(service_witness(), config_sha=config_sha, port=port)
            entry['service_after'] = after
            require(after == before, 'original actor changed during episode')
            receipt = validate(run_dir, task=ledger['task'], seed=seed, args=args,
                snapshot_sha=ledger['snapshot_sha256'], expected_head=ledger['snapshot_head'], server_sha=config_sha)
            require(receipt.get('status') == 'complete'
                and receipt.get('complete_worker_native_HTTP_segment_join_verified') is True
                and receipt.get('optimizer_admission') is False, 'new genuine all-call completion required')
            require(receipt.get('rollout_id') and receipt['rollout_id'] not in rollouts, 'duplicate or missing rollout identity')
            require((receipt.get('grader_version'), receipt.get('grader_image_id')) == grader, 'external grader drift')
            rollouts.add(receipt['rollout_id'])
            entry.update(receipt)
            require(monotonic() <= deadline, 'remaining activity deadline exceeded during validation')
        except Exception as exc:
            entry.update(status='invalid', error_type=type(exc).__name__, error=str(exc))
            if launched and 'docker_cleanup' not in entry:
                try:
                    entry['docker_cleanup'] = docker_cleanup(run_dir)
                    require(entry['docker_cleanup'].get('reconciled') is True, 'owned failure cleanup incomplete')
                except Exception as cleanup_exc:
                    entry['docker_cleanup_error'] = f'{type(cleanup_exc).__name__}: {cleanup_exc}'
            if launched and 'service_after' not in entry:
                try:
                    entry['service_after_failure'] = original._binding(service_witness(), config_sha=config_sha, port=port)
                except Exception as witness_exc:
                    entry['service_after_failure_error'] = f'{type(witness_exc).__name__}: {witness_exc}'
            try:
                entry['owned_docker_reconciled'] = bool(docker_witness(group))
            except Exception as witness_exc:
                entry['owned_docker_reconciled'] = False
                entry['docker_witness_error'] = f'{type(witness_exc).__name__}: {witness_exc}'
            ledger['status'] = 'incomplete'
            ledger['activity_seconds_charged_total'] = charged + monotonic()-started
            original._save(destination, ledger)
            return ledger
        ledger['activity_seconds_charged_total'] = charged + monotonic()-started
        original._save(destination, ledger)
    ledger['status'] = 'complete'
    original._save(destination, ledger)
    return ledger


def run(path):
    manifest, snapshot, parent, group, config = preflight(path)
    import qatservicev92_launcher as launcher
    from qatservicev92_witness import ServiceWitness
    from real5_live_witness_v1 import DockerWitness
    from real5_cleanup_v1 import AttemptDockerCleanup
    from real5_complete_capture_v2 import AttemptValidator

    launcher.verify_sources()
    service = ServiceWitness(unit=launcher.UNIT, config_path=config, base_url=parent['base_url'],
        expected_gpu_uuids=parent['expected_gpu_uuids'])
    live = service()
    require(all(live.get(key) == value for key, value in parent['original_service_owner'].items()),
        'live actor differs from the original service owner')
    baseline = snapshot['immutable_baseline']
    validator = AttemptValidator(artifact=launcher.ARTIFACT, service=service,
        baseline_path=Path(baseline['path']), baseline_sha256=baseline['sha256'],
        recover_run_dir=Path(snapshot['completed_receipt']['run_dir']),
        join_output=Path(snapshot['complete_capture_join']['path']))
    proof = snapshot['validation_receipt']
    restored = validator.restore_verified_recovery(Path(proof['path']), proof['sha256'])
    require(all(snapshot['completed_receipt'].get(key) == value for key, value in restored.items()
        if key in snapshot['completed_receipt']), 'restored proof differs from immutable completed receipt')

    def runner(argv, run_dir, timeout, environment):
        require(argv[:2] == [str(original.prior.AGENT_PYTHON), str(original.prior.RUNNER)], 'frozen original runner command differs')
        actual = [argv[0], str(LAB / 'adapters/real5_capture_runner_v3.py'), *argv[2:]]
        original.prior.save(run_dir / 'actual_capture_runner_command_v3.json',
            {'command': actual, 'original_controller_command': argv,
             'capture_runner_sha256': manifest['source_sha256']['grpo_workstation_lab/adapters/real5_capture_runner_v3.py']})
        return original.run_bounded(actual, run_dir, timeout, environment)

    result = collect(group=group, snapshot=snapshot, parent=parent, service_witness=service,
        docker_witness=DockerWitness(), docker_cleanup=AttemptDockerCleanup(), runner=runner, validate=validator)
    original.prior.save(group / 'collection_binding_recovery_v1.json', {
        'schema_version': 1, 'kind': 'real5_K6_capture_recovery_collection_binding_v1', 'status': result['status'],
        'parent_manifest_path': str(Path(path).resolve()), 'parent_manifest_sha256': original.prior.sha256(Path(path)),
        'original_failed_ledger_preserved': True, 'recovered_completion_snapshot': manifest['recovered_completion_snapshot'],
        'selected_resident_evidence_scope': 'selected_bytes_and_quant_structure',
        'full_resident_weight_equivalence_verified': False, 'numerical_actor_qualification': False,
        'optimizer_admission': False, 'original_service_owner': parent['original_service_owner']})
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    args = parser.parse_args()
    require(os.environ.get('INVOCATION_ID') and any(UNIT in Path(row.split(':', 2)[-1]).parts
        for row in Path('/proc/self/cgroup').read_text().splitlines()), 'exact root-owned recovery collector cgroup required')
    print(json.dumps(run(args.manifest)), flush=True)
